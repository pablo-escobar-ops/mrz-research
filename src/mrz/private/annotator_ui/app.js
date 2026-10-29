// MRZ Review: client of mrz.private.annotator. Offline, no dependencies.
"use strict";

const TOKEN = document.querySelector('meta[name="mrz-token"]').content;
const LAYOUTS = { TD3: [2, 44], TD2: [2, 36], TD1: [3, 30] };
const LOW_CONFIDENCE = 0.9;
const ROW_H = 44;
const HANDLE_HIT = 12;
const CHECK_NAMES = {
  document_number: "Document number",
  birth_date: "Birth date",
  expiry_date: "Expiry date",
  personal_number: "Personal number",
  composite: "Composite",
};
const FIELD_NAMES = [
  ["document_code", "Type"],
  ["issuing_state", "Issuing state"],
  ["document_number", "Number"],
  ["surname", "Surname"],
  ["given_names", "Given names"],
  ["nationality", "Nationality"],
  ["birth_date", "Birth"],
  ["sex", "Sex"],
  ["expiry_date", "Expiry"],
];
const CORNERS = ["top-left", "top-right", "bottom-right", "bottom-left"];
const DRAW_STEPS = [
  "Click the top-left corner of the first MRZ line — or drag a box",
  "Click the top-right corner of the first line",
  "Click the bottom-right corner of the last line",
  "Click the bottom-left corner of the last line",
];

// --- icons (SF Symbols-like) ------------------------------------------------------------------
const ICONS = {
  search: '<circle cx="7" cy="7" r="4.5"/><path d="M10.5 10.5 14 14"/>',
  chevrons: '<path d="M5.5 6.5 8 4l2.5 2.5M5.5 9.5 8 12l2.5-2.5"/>',
  "chevron-left": '<path d="M10 3 5 8l5 5"/>',
  "chevron-right": '<path d="m6 3 5 5-5 5"/>',
  cursor: '<path d="M4.5 2.5v10.2l2.7-2.5 1.9 4 1.7-.8-1.9-3.9h3.7z"/>',
  pen: '<path d="M11 2.8 13.2 5l-7.9 7.9-2.8.6.6-2.8z"/><path d="m9.6 4.2 2.2 2.2"/>',
  wand: '<path d="m2.5 13.5 8.2-8.2"/><path d="m9.4 4 2.6 2.6"/><path d="M12.5 1.5v2.4M11.3 2.7h2.4M14.2 7v1.6M13.4 7.8H15M5.5 1.5v1.6M4.7 2.3h1.6"/>',
  rotate: '<path d="M13 8.5A5 5 0 1 1 11.4 4.6"/><path d="M12 1.8V5H8.8"/>',
  lines: '<rect x="2" y="3.5" width="12" height="3.5" rx="1"/><rect x="2" y="9" width="12" height="3.5" rx="1"/>',
  minus: '<path d="M3.5 8h9"/>',
  plus: '<path d="M8 3.5v9M3.5 8h9"/>',
  keyboard: '<rect x="1.5" y="4" width="13" height="8.5" rx="1.6"/><path d="M4.2 6.8h.01M6.7 6.8h.01M9.3 6.8h.01M11.8 6.8h.01M5 9.8h6"/>',
  flag: '<path d="M3.5 14.2V2.4"/><path d="M3.5 2.8h8.6l-2 3.1 2 3.1H3.5"/>',
  slash: '<circle cx="8" cy="8" r="5.8"/><path d="m3.9 12.1 8.2-8.2"/>',
  check: '<path d="m3.2 8.6 3 3 6.6-7.4"/>',
  "check-circle": '<circle cx="8" cy="8" r="6.5"/><path d="m5.1 8.2 2 2 3.9-4.5"/>',
  "x-circle": '<circle cx="8" cy="8" r="6.5"/><path d="m5.8 5.8 4.4 4.4M10.2 5.8l-4.4 4.4"/>',
  warning: '<path d="M8 2.2 14.6 13.6H1.4z"/><path d="M8 6.6v3.3M8 11.7v.01"/>',
  "st-todo": '<circle cx="8" cy="8" r="6"/>',
  "st-done": '<circle cx="8" cy="8" r="6.8" fill="currentColor" stroke="none"/><path d="m5.1 8.2 2 2 3.9-4.5" stroke="#fff"/>',
  "st-flagged": '<path d="M4 14.2V2.4"/><path d="M4 2.8h8.6l-2 3.1 2 3.1H4z" fill="currentColor"/>',
  "st-excluded": '<circle cx="8" cy="8" r="6"/><path d="m3.9 12.1 8.2-8.2"/>',
};
const svg = (name) =>
  `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" ` +
  `stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name]}</svg>`;

// --- helpers ----------------------------------------------------------------------------------
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const el = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
};
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const clone = (v) => (v == null ? v : JSON.parse(JSON.stringify(v)));
const fmtInt = (n) => n.toLocaleString();
const debounce = (fn, ms) => {
  let t = 0;
  return (...args) => {
    clearTimeout(t);
    t = setTimeout(() => fn(...args), ms);
  };
};
const sanitize = (text) =>
  (text || "").toUpperCase().replace(/[ \t]/g, "<").replace(/[^0-9A-Z<]/g, "");

async function api(method, path, body) {
  const options = { method, headers: { "X-MRZ-Token": TOKEN } };
  if (body !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  const res = await fetch(`/api/${path}`, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `${res.status} ${res.statusText}`);
  return data;
}
const imageUrl = (i) => `/api/items/${i}/image?t=${encodeURIComponent(TOKEN)}`;

// --- state ------------------------------------------------------------------------------------
const S = {
  items: [],
  summary: null,
  filter: "todo",
  scope: "all",
  query: "",
  visible: [],
  current: -1,
  detail: null,
  quad: null, // [[x, y] x 4] image pixels, TL TR BR BL
  quadSource: null, // saved | csv | detector | manual
  suggestion: null,
  lines: [],
  capture: "photo",
  preview: null,
  check: null,
  undo: [],
  redo: [],
  selected: -1,
  tool: "adjust",
  drawPts: null,
  showLines: true,
  overwrite: true,
  dirty: false,
  img: null,
  view: { scale: 1, tx: 0, ty: 0 },
  loadSeq: 0,
  caret: null, // {line, col}
  space: false,
  pointer: null,
  hover: null,
};
const images = new Map(); // item index -> HTMLImageElement (current + prefetched)

// --- colors (follow the system appearance) ---------------------------------------------------
let C = {};
function readColors() {
  const css = getComputedStyle(document.documentElement);
  const v = (n) => css.getPropertyValue(n).trim();
  C = { accent: v("--accent"), orange: v("--orange"), purple: v("--purple"), green: v("--green") };
}
const rgba = (hex, a) => {
  const m = /^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(hex);
  return m ? `rgba(${parseInt(m[1], 16)},${parseInt(m[2], 16)},${parseInt(m[3], 16)},${a})` : hex;
};

// --- sidebar ----------------------------------------------------------------------------------
const list = $("#list");
const spacer = $("#list-spacer");

function matches(it, q) {
  return (S.filter === "all" || it.status === S.filter) && inScope(it, q);
}

function inScope(it, q) {
  if (S.scope === "trainval" && it.split !== "train" && it.split !== "val") return false;
  if (["train", "val", "test"].includes(S.scope) && it.split !== S.scope) return false;
  if (S.scope === "badlabel" && it.label_ok) return false;
  return !q || it.name.toLowerCase().includes(q);
}

function applyFilter() {
  const q = S.query.trim().toLowerCase();
  S.visible = S.items.filter((it) => it.i === S.current || matches(it, q)).map((it) => it.i);
  $("#count").textContent = `${fmtInt(S.visible.length)} shown`;
  renderList();
}

function itemSub(it) {
  const layout = it.lines === 3 ? "TD1" : it.width === 36 ? "TD2" : it.width === 44 ? "TD3" : "?";
  const parts = [it.split, layout];
  if (it.doc_photos > 1) parts.push(`${it.doc_photos} photos`);
  if (it.status === "done" && !it.quad) parts.push("text only");
  return parts.join(" · ");
}

function renderList() {
  spacer.style.height = `${S.visible.length * ROW_H + 12}px`;
  const top = list.scrollTop;
  const first = Math.max(0, Math.floor(top / ROW_H) - 6);
  const last = Math.min(S.visible.length, Math.ceil((top + list.clientHeight) / ROW_H) + 6);
  $$(".row", list).forEach((r) => r.remove());
  const frag = document.createDocumentFragment();
  for (let pos = first; pos < last; pos++) {
    const it = S.items[S.visible[pos]];
    const row = el("div", `row${it.i === S.current ? " current" : ""}`);
    row.style.top = `${pos * ROW_H}px`;
    row.setAttribute("role", "option");
    row.setAttribute("aria-selected", String(it.i === S.current));
    row.dataset.i = it.i;
    const st = el("span", `icon st-${it.status}`);
    st.innerHTML = svg(`st-${it.status}`);
    const text = el("div", "row-text");
    text.append(el("div", "row-name", it.name), el("div", "row-sub", itemSub(it)));
    row.append(st, text);
    if (!it.label_ok) {
      const warn = el("span", "icon row-warn");
      warn.innerHTML = svg("warning");
      warn.title = "The label's check digits fail";
      row.append(warn);
    }
    frag.append(row);
  }
  list.append(frag);
}

function scrollToCurrent() {
  const pos = S.visible.indexOf(S.current);
  if (pos < 0) return;
  const y = pos * ROW_H;
  if (y < list.scrollTop + 4) list.scrollTop = y - 4;
  else if (y + ROW_H > list.scrollTop + list.clientHeight - 12)
    list.scrollTop = y + ROW_H - list.clientHeight + 12;
  renderList();
}

function renderSummary() {
  const s = S.summary;
  if (!s) return;
  const reviewed = s.total - s.status.todo;
  $("#progress-main").textContent = `${fmtInt(reviewed)} of ${fmtInt(s.total)} reviewed`;
  $("#progress-sub").textContent =
    `${fmtInt(s.status.done)} done · ${fmtInt(s.status.flagged)} flagged · ` +
    `${fmtInt(s.status.excluded)} excluded`;
  const r = 16;
  const circ = 2 * Math.PI * r;
  const share = s.total ? reviewed / s.total : 0;
  $("#ring").innerHTML =
    `<svg viewBox="0 0 40 40"><circle class="track" cx="20" cy="20" r="${r}" fill="none" stroke-width="5"/>` +
    `<circle class="value" cx="20" cy="20" r="${r}" fill="none" stroke-width="5" stroke-linecap="round" ` +
    `stroke-dasharray="${circ}" stroke-dashoffset="${circ * (1 - share)}"/></svg>`;
  const goal = s.detector_min_images;
  $("#goal-count").textContent = `${fmtInt(s.detector_quads)} / ${fmtInt(goal)} train+val corners`;
  $("#goal-fill").style.width = `${Math.min(100, (100 * s.detector_quads) / Math.max(1, goal))}%`;
  $("#goal").classList.toggle("met", s.detector_quads >= goal);
  renderModels();
}

function renderModels() {
  const state = S.summary ? S.summary.models : "off";
  const node = $("#models");
  node.className =
    state === "ready" ? "models-ready" : state === "loading" ? "models-loading" : "models-off";
  node.textContent =
    state === "ready"
      ? "Baseline ready"
      : state === "loading"
        ? "Loading baseline…"
        : state === "off"
          ? "Off"
          : `Unavailable ${state.replace("unavailable", "").trim()}`;
  $("#detect").disabled = state !== "ready";
}
const modelsReady = () => S.summary && S.summary.models === "ready";

// --- viewer -----------------------------------------------------------------------------------
const stage = $("#stage");
const canvas = $("#canvas");
const ctx = canvas.getContext("2d");
const loupe = $("#loupe");
const lctx = loupe.getContext("2d");
let dpr = window.devicePixelRatio || 1;

function resizeCanvas() {
  dpr = window.devicePixelRatio || 1;
  const r = stage.getBoundingClientRect();
  canvas.width = Math.round(r.width * dpr);
  canvas.height = Math.round(r.height * dpr);
  draw();
}

const toScreen = ([x, y]) => [x * S.view.scale + S.view.tx, y * S.view.scale + S.view.ty];
const toImage = (sx, sy) => [(sx - S.view.tx) / S.view.scale, (sy - S.view.ty) / S.view.scale];

function fit() {
  if (!S.img) return;
  const r = stage.getBoundingClientRect();
  const pad = 28;
  const scale = Math.min(
    (r.width - 2 * pad) / S.img.naturalWidth,
    (r.height - 2 * pad) / S.img.naturalHeight,
  );
  S.view.scale = clamp(scale, 0.01, 8);
  S.view.tx = (r.width - S.img.naturalWidth * S.view.scale) / 2;
  S.view.ty = (r.height - S.img.naturalHeight * S.view.scale) / 2;
  updateZoomLabel();
  draw();
}

function zoomToQuad() {
  if (!S.quad) return fit();
  const xs = S.quad.map((p) => p[0]);
  const ys = S.quad.map((p) => p[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const r = stage.getBoundingClientRect();
  const w = x1 - x0;
  const h = y1 - y0;
  const scale = clamp(Math.min((r.width - 80) / w, (r.height - 80) / Math.max(h, w / 6)), 0.02, 16);
  S.view.scale = scale;
  S.view.tx = r.width / 2 - ((x0 + x1) / 2) * scale;
  S.view.ty = r.height / 2 - ((y0 + y1) / 2) * scale;
  updateZoomLabel();
  draw();
}

function zoomAt(sx, sy, factor) {
  const scale = clamp(S.view.scale * factor, 0.02, 16);
  const k = scale / S.view.scale;
  S.view.tx = sx - (sx - S.view.tx) * k;
  S.view.ty = sy - (sy - S.view.ty) * k;
  S.view.scale = scale;
  updateZoomLabel();
  draw();
}
function zoomCenter(factor) {
  const r = stage.getBoundingClientRect();
  zoomAt(r.width / 2, r.height / 2, factor);
}
function updateZoomLabel() {
  $("#zoom-label").textContent = `${Math.round(S.view.scale * 100)}%`;
}

function quadPath(c, pts) {
  c.beginPath();
  pts.forEach(([x, y], k) => (k ? c.lineTo(x, y) : c.moveTo(x, y)));
  c.closePath();
}

function draw() {
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!S.img) return;
  ctx.imageSmoothingEnabled = S.view.scale < 2;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(
    S.img,
    S.view.tx,
    S.view.ty,
    S.img.naturalWidth * S.view.scale,
    S.img.naturalHeight * S.view.scale,
  );
  if (S.showLines && S.preview && S.quad) {
    S.preview.lines.forEach((line, k) => {
      const pts = line.quad.map(toScreen);
      quadPath(ctx, pts);
      ctx.fillStyle = rgba(C.orange, 0.12);
      ctx.fill();
      ctx.lineWidth = 1.25;
      ctx.strokeStyle = rgba(C.orange, line.refined ? 0.95 : 0.55);
      ctx.setLineDash(line.refined ? [] : [4, 3]);
      ctx.stroke();
      ctx.setLineDash([]);
      const [x, y] = pts[0];
      const [, y3] = pts[3];
      ctx.font = "600 11px -apple-system, 'Segoe UI', sans-serif";
      ctx.textBaseline = "middle";
      ctx.textAlign = "right";
      ctx.fillStyle = C.orange;
      ctx.fillText(String(k + 1), x - 6, (y + y3) / 2);
    });
  }
  if (S.quad) drawQuad(S.quad.map(toScreen));
  if (S.drawPts) {
    const pts = S.drawPts.map(toScreen);
    if (S.hover && S.drawPts.length < 4 && !S.drawPts.rect) pts.push(S.hover);
    ctx.strokeStyle = C.accent;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    pts.forEach(([x, y], k) => (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    if (S.drawPts.rect) ctx.closePath();
    ctx.stroke();
    ctx.setLineDash([]);
    S.drawPts.map(toScreen).forEach(([x, y]) => handle(x, y, false, true));
  }
}

function handle(x, y, selected, hot) {
  ctx.beginPath();
  ctx.arc(x, y, selected ? 7 : hot ? 6.5 : 5.5, 0, 2 * Math.PI);
  ctx.fillStyle = selected ? C.accent : "#fff";
  ctx.fill();
  ctx.lineWidth = 2;
  ctx.strokeStyle = C.accent;
  ctx.stroke();
}

function drawQuad(pts) {
  const proposed = S.quadSource === "detector";
  const color = proposed ? C.purple : C.accent;
  quadPath(ctx, pts);
  ctx.fillStyle = rgba(color, 0.08);
  ctx.fill();
  ctx.lineWidth = 1.5;
  ctx.strokeStyle = color;
  ctx.setLineDash(proposed ? [6, 4] : []);
  ctx.stroke();
  ctx.setLineDash([]);
  // The top edge (reading direction): thicker, with an arrow towards top-right.
  const [a, b] = pts;
  ctx.lineWidth = 3.5;
  ctx.beginPath();
  ctx.moveTo(...a);
  ctx.lineTo(...b);
  ctx.stroke();
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const len = Math.hypot(dx, dy) || 1;
  const [ux, uy] = [dx / len, dy / len];
  const mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
  const off = 12;
  const tip = [mid[0] + ux * 8 + uy * off, mid[1] + uy * 8 - ux * off];
  ctx.beginPath();
  ctx.moveTo(mid[0] - ux * 8 + uy * off, mid[1] - uy * 8 - ux * off);
  ctx.lineTo(...tip);
  ctx.moveTo(tip[0] - ux * 5 + uy * 4, tip[1] - uy * 5 - ux * 4);
  ctx.lineTo(...tip);
  ctx.lineTo(tip[0] - ux * 5 - uy * 4, tip[1] - uy * 5 + ux * 4);
  ctx.lineWidth = 2;
  ctx.stroke();
  // Edge midpoints (drag an edge) and corners.
  for (let k = 0; k < 4; k++) {
    const p = pts[k];
    const q = pts[(k + 1) % 4];
    ctx.fillStyle = "#fff";
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.rect((p[0] + q[0]) / 2 - 3.5, (p[1] + q[1]) / 2 - 3.5, 7, 7);
    ctx.fill();
    ctx.stroke();
  }
  pts.forEach(([x, y], k) => {
    const hot = S.pointer && S.pointer.corner === k;
    handle(x, y, S.selected === k, hot);
  });
}

function drawLoupe(sx, sy, focus) {
  if (!S.img) return;
  const size = loupe.width;
  const mag = Math.max(3, S.view.scale * 4);
  const half = size / 2 / mag;
  const [cx, cy] = focus;
  lctx.save();
  lctx.clearRect(0, 0, size, size);
  lctx.beginPath();
  lctx.arc(size / 2, size / 2, size / 2, 0, 2 * Math.PI);
  lctx.clip();
  lctx.fillStyle = "#000";
  lctx.fillRect(0, 0, size, size);
  lctx.imageSmoothingEnabled = false;
  lctx.drawImage(S.img, cx - half, cy - half, 2 * half, 2 * half, 0, 0, size, size);
  if (S.quad) {
    const pts = S.quad.map(([x, y]) => [(x - cx + half) * mag, (y - cy + half) * mag]);
    quadPath(lctx, pts);
    lctx.strokeStyle = C.accent;
    lctx.lineWidth = 1.5;
    lctx.stroke();
  }
  lctx.strokeStyle = "rgba(255,255,255,0.9)";
  lctx.lineWidth = 1;
  lctx.beginPath();
  lctx.moveTo(size / 2, size / 2 - 12);
  lctx.lineTo(size / 2, size / 2 + 12);
  lctx.moveTo(size / 2 - 12, size / 2);
  lctx.lineTo(size / 2 + 12, size / 2);
  lctx.stroke();
  lctx.restore();
  const r = stage.getBoundingClientRect();
  let left = sx + 28;
  let top = sy - size - 28;
  if (left + size > r.width) left = sx - size - 28;
  if (top < 0) top = sy + 28;
  loupe.style.left = `${left}px`;
  loupe.style.top = `${top}px`;
  loupe.hidden = false;
}

// --- quad editing -----------------------------------------------------------------------------
function snapshot() {
  return { quad: clone(S.quad), lines: [...S.lines], source: S.quadSource };
}
let lastTyping = 0;
function pushUndo(typing = false) {
  const now = Date.now();
  if (typing && now - lastTyping < 900) {
    lastTyping = now;
    return;
  }
  lastTyping = typing ? now : 0;
  S.undo.push(snapshot());
  if (S.undo.length > 200) S.undo.shift();
  S.redo = [];
}
function restore(snap) {
  const quadChanged = JSON.stringify(snap.quad) !== JSON.stringify(S.quad);
  const countChanged = snap.lines.length !== S.lines.length;
  S.quad = clone(snap.quad);
  S.quadSource = snap.source;
  S.lines = [...snap.lines];
  markDirty();
  if (quadChanged || countChanged) schedulePreview();
  renderLines();
  renderLayout();
  renderQuadSource();
  scheduleCheck();
  draw();
}
function undo() {
  if (!S.undo.length) return;
  S.redo.push(snapshot());
  restore(S.undo.pop());
  lastTyping = 0;
}
function redo() {
  if (!S.redo.length) return;
  S.undo.push(snapshot());
  restore(S.redo.pop());
  lastTyping = 0;
}

function setQuad(quad, source = "manual") {
  S.quad = quad;
  S.quadSource = source;
  if (source === "manual") markDirty();
  renderQuadSource();
  schedulePreview();
  draw();
}

function rotateQuad(steps) {
  if (!S.quad) return;
  pushUndo();
  const q = S.quad;
  const turned = steps === 2 ? [q[2], q[3], q[0], q[1]] : [q[3], q[0], q[1], q[2]];
  setQuad(turned);
  hint("Reading direction turned: the thick edge is the top of the first line", 2200);
}

function nudge(dx, dy, whole) {
  if (!S.quad) return;
  pushUndo(true);
  const q = clone(S.quad);
  const idx = whole || S.selected < 0 ? [0, 1, 2, 3] : [S.selected];
  idx.forEach((k) => {
    q[k][0] += dx;
    q[k][1] += dy;
  });
  setQuad(q);
}

function hitTest(sx, sy) {
  if (!S.quad) return null;
  const pts = S.quad.map(toScreen);
  let best = null;
  pts.forEach(([x, y], k) => {
    const d = Math.hypot(sx - x, sy - y);
    if (d < HANDLE_HIT && (!best || d < best.d)) best = { kind: "corner", k, d };
  });
  if (best) return best;
  for (let k = 0; k < 4; k++) {
    const [p, q] = [pts[k], pts[(k + 1) % 4]];
    const d = Math.hypot(sx - (p[0] + q[0]) / 2, sy - (p[1] + q[1]) / 2);
    if (d < HANDLE_HIT) return { kind: "edge", k, d };
  }
  return insidePolygon([sx, sy], pts) ? { kind: "move" } : null;
}

function insidePolygon([px, py], poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i];
    const [xj, yj] = poly[j];
    if (yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

function setTool(tool) {
  S.tool = tool;
  S.drawPts = tool === "draw" ? [] : null;
  if (tool !== "draw") loupe.hidden = true;
  $$("#tool button").forEach((b) => b.classList.toggle("on", b.dataset.value === tool));
  stage.classList.toggle("draw", tool === "draw");
  updateStageHint();
  draw();
}

function finishDraw(quad) {
  pushUndo();
  S.drawPts = null;
  setTool("adjust");
  setQuad(quad);
  zoomToQuadIfSmall();
}
function zoomToQuadIfSmall() {
  if (!S.quad) return;
  const xs = S.quad.map((p) => p[0]);
  if ((Math.max(...xs) - Math.min(...xs)) * S.view.scale < 260) zoomToQuad();
}

function updateStageHint() {
  let text = "";
  if (S.tool === "draw" && S.drawPts) text = DRAW_STEPS[Math.min(S.drawPts.length, 3)];
  else if (!S.quad && S.img)
    text = modelsReady()
      ? "Press A to propose the MRZ corners, or D to draw them"
      : "Press D to draw the MRZ block: four corners, top-left first";
  else if (S.selected >= 0)
    text = `${CORNERS[S.selected]} corner · arrows nudge 1 px, ⇧ 10 px · C next corner · Esc`;
  $("#stage-hint").textContent = text;
}
let hintTimer = 0;
function hint(text, ms = 2600) {
  $("#stage-hint").textContent = text;
  clearTimeout(hintTimer);
  hintTimer = setTimeout(updateStageHint, ms);
}

canvas.addEventListener("pointerdown", (e) => {
  if (!S.img) return;
  canvas.setPointerCapture(e.pointerId);
  const sx = e.offsetX;
  const sy = e.offsetY;
  const panning = S.space || e.button === 1 || e.button === 2;
  if (panning) {
    S.pointer = { mode: "pan", sx, sy, tx: S.view.tx, ty: S.view.ty };
    stage.classList.add("panning");
    return;
  }
  if (S.tool === "draw" || !S.quad) {
    if (S.tool !== "draw") setTool("draw");
    S.pointer = { mode: "draw", sx, sy, start: toImage(sx, sy), moved: false };
    return;
  }
  const hit = hitTest(sx, sy);
  if (!hit) {
    S.selected = -1;
    S.pointer = { mode: "pan", sx, sy, tx: S.view.tx, ty: S.view.ty };
    stage.classList.add("panning");
    updateStageHint();
    draw();
    return;
  }
  S.pointer = { mode: hit.kind, k: hit.k, corner: hit.kind === "corner" ? hit.k : null };
  S.pointer.before = snapshot();
  S.pointer.start = toImage(sx, sy);
  S.pointer.quad = clone(S.quad);
  if (hit.kind === "corner") {
    S.selected = hit.k;
    S.pointer.grab = [S.quad[hit.k][0] - S.pointer.start[0], S.quad[hit.k][1] - S.pointer.start[1]];
    drawLoupe(sx, sy, S.quad[hit.k]);
  }
  updateStageHint();
  draw();
});

canvas.addEventListener("pointermove", (e) => {
  const sx = e.offsetX;
  const sy = e.offsetY;
  const p = S.pointer;
  if (!p) {
    S.hover = [sx, sy];
    if (S.tool === "draw") {
      draw();
      if (S.img) drawLoupe(sx, sy, toImage(sx, sy));
    } else {
      const hit = hitTest(sx, sy);
      stage.classList.toggle("handle", !!hit && !S.space);
    }
    return;
  }
  if (p.mode === "pan") {
    S.view.tx = p.tx + sx - p.sx;
    S.view.ty = p.ty + sy - p.sy;
    draw();
    return;
  }
  const [ix, iy] = toImage(sx, sy);
  if (p.mode === "draw") {
    if (!p.moved && Math.hypot(sx - p.sx, sy - p.sy) > 6) p.moved = true;
    if (p.moved) {
      const [x0, y0] = p.start;
      S.drawPts = [
        [x0, y0],
        [ix, y0],
        [ix, iy],
        [x0, iy],
      ];
      S.drawPts.rect = true;
      draw();
    }
    drawLoupe(sx, sy, [ix, iy]);
    return;
  }
  const q = clone(p.quad);
  const [dx, dy] = [ix - p.start[0], iy - p.start[1]];
  if (p.mode === "corner") {
    q[p.k] = [ix + p.grab[0], iy + p.grab[1]];
    drawLoupe(sx, sy, q[p.k]);
  } else if (p.mode === "edge") {
    [p.k, (p.k + 1) % 4].forEach((k) => {
      q[k] = [p.quad[k][0] + dx, p.quad[k][1] + dy];
    });
  } else {
    q.forEach((pt, k) => {
      q[k] = [p.quad[k][0] + dx, p.quad[k][1] + dy];
    });
  }
  S.quad = q;
  S.quadSource = "manual";
  draw();
});

function endPointer(e) {
  const p = S.pointer;
  S.pointer = null;
  loupe.hidden = S.tool !== "draw";
  stage.classList.remove("panning");
  if (!p) return;
  if (p.mode === "draw") {
    if (p.moved && S.drawPts && S.drawPts.rect) {
      const [[x0, y0], , [x1, y1]] = S.drawPts;
      const [l, r, t, b] = [Math.min(x0, x1), Math.max(x0, x1), Math.min(y0, y1), Math.max(y0, y1)];
      if (r - l > 4 && b - t > 2)
        return finishDraw([
          [l, t],
          [r, t],
          [r, b],
          [l, b],
        ]);
      S.drawPts = [];
    } else if (e && e.type === "pointerup") {
      S.drawPts = S.drawPts && !S.drawPts.rect ? S.drawPts : [];
      S.drawPts.push(p.start);
      if (S.drawPts.length === 4) return finishDraw(S.drawPts.map((pt) => [...pt]));
    }
    updateStageHint();
    draw();
    return;
  }
  if (p.mode !== "pan" && JSON.stringify(p.quad) !== JSON.stringify(S.quad)) {
    S.undo.push(p.before);
    S.redo = [];
    setQuad(S.quad);
  }
  draw();
}
canvas.addEventListener("pointerup", endPointer);
canvas.addEventListener("pointercancel", endPointer);
canvas.addEventListener("pointerleave", () => {
  S.hover = null;
  if (!S.pointer) loupe.hidden = true;
  if (S.tool === "draw") draw();
});
canvas.addEventListener("contextmenu", (e) => e.preventDefault());
canvas.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    const speed = e.ctrlKey ? 0.012 : e.deltaMode === 1 ? 0.06 : 0.0022;
    zoomAt(e.offsetX, e.offsetY, Math.exp(-e.deltaY * speed));
  },
  { passive: false },
);

// --- lines panel ------------------------------------------------------------------------------
const linesBox = $("#lines");
const measure = document.createElement("canvas").getContext("2d");
let monoFamily = "";

function layoutOf(lines) {
  for (const [name, [n, w]] of Object.entries(LAYOUTS))
    if (lines.length === n && lines.every((l) => l.length === w)) return name;
  return null;
}
function expectedWidth() {
  const name = layoutOf(S.lines);
  if (name) return LAYOUTS[name][1];
  const byCount = { 2: 44, 3: 30 }[S.lines.length];
  return byCount || Math.max(1, ...S.lines.map((l) => l.length));
}

function renderLines() {
  linesBox.textContent = "";
  $("#lines-empty").hidden = !!S.quad;
  S.lines.forEach((text, i) => {
    const pv = S.preview && S.preview.lines[i];
    const row = el("div", "line");
    row.dataset.line = i;
    row.append(el("div", "line-num", String(i + 1)));
    const col = el("div", "line-main");
    if (pv) {
      const wrap = el("div", "crop-wrap");
      const img = el("img");
      img.src = pv.crop;
      img.alt = `Line ${i + 1} crop`;
      img.draggable = false;
      const marker = el("div", "crop-col");
      marker.hidden = true;
      wrap.append(img, marker);
      if (!pv.refined) {
        const flag = el("span", "crop-flag", "line not found by ink profile");
        flag.title = "The splitter kept an equidistant band: check the corners";
        wrap.append(flag);
      }
      col.append(wrap);
    }
    const editor = el("div", "editor");
    const backdrop = el("div", "editor-backdrop");
    const input = el("input");
    Object.assign(input, { type: "text", value: text, spellcheck: false, autocomplete: "off" });
    input.setAttribute("autocapitalize", "characters");
    input.setAttribute("aria-label", `MRZ line ${i + 1}`);
    input.dataset.line = i;
    editor.append(backdrop, input);
    col.append(editor);
    const reading = el("div", "reading");
    reading.dataset.line = i;
    col.append(reading);
    const side = el("div", "line-side");
    side.append(el("span", "len"));
    row.append(col, side);
    linesBox.append(row);
    bindEditor(input);
    reading.addEventListener("click", () => useReading(i));
  });
  requestAnimationFrame(alignLines);
  decorateLines();
}

function advanceRatio(family) {
  measure.font = `500 100px ${family}`;
  return measure.measureText("M").width / 100;
}

function alignLines() {
  $$(".line", linesBox).forEach((row) => {
    const i = Number(row.dataset.line);
    const input = $("input", row);
    const editor = $(".editor", row);
    const W = editor.clientWidth;
    if (!W) return;
    if (!monoFamily) monoFamily = getComputedStyle(input).fontFamily;
    const pv = S.preview && S.preview.lines[i];
    const [a, b] = pv ? pv.inner : [0.03, 0.97];
    const n = expectedWidth();
    // Without a crop there is nothing to align with: plain monospace spacing.
    const cell = pv ? ((b - a) * W) / n : Math.min(((b - a) * W) / n, 19);
    const ratio = advanceRatio(monoFamily);
    const fs = clamp((0.9 * cell) / ratio, 8, 21);
    const ls = cell - ratio * fs;
    const pad = a * W + ls / 2;
    for (const node of [input, $(".editor-backdrop", row)]) {
      node.style.fontSize = `${fs}px`;
      node.style.letterSpacing = `${ls}px`;
      node.style.paddingLeft = `${pad}px`;
    }
    const reading = $(".reading", row);
    const fr = fs * 0.85;
    const lr = cell - ratio * fr;
    reading.style.fontSize = `${fr}px`;
    reading.style.letterSpacing = `${lr}px`;
    reading.style.paddingLeft = `${a * W + lr / 2}px`;
    row.dataset.cell = cell;
    row.dataset.a = a * W;
  });
  decorateLines();
}

function badChecks() {
  const out = new Set();
  if (S.check && S.check.checks)
    S.check.checks.filter((c) => !c.ok).forEach((c) => out.add(`${c.line}:${c.col}`));
  return out;
}

function decorateLines() {
  const bad = badChecks();
  const n = expectedWidth();
  $$(".line", linesBox).forEach((row) => {
    const i = Number(row.dataset.line);
    const text = S.lines[i] || "";
    const pv = S.preview && S.preview.lines[i];
    const reading = pv ? pv.reading : null;
    const cell = Number(row.dataset.cell || 0);
    const a = Number(row.dataset.a || 0);
    // Marks behind the editable text: differences from the model reading, failed check digits,
    // and the caret column.
    const backdrop = $(".editor-backdrop", row);
    backdrop.textContent = "";
    if (cell) {
      const mark = (k, cls) => {
        const m = el("span", cls);
        m.style.position = "absolute";
        m.style.top = "4px";
        m.style.bottom = "4px";
        m.style.left = `${a + k * cell}px`;
        m.style.width = `${cell}px`;
        backdrop.append(m);
      };
      for (let k = 0; k < Math.max(text.length, reading ? reading.length : 0); k++) {
        if (bad.has(`${i}:${k}`)) mark(k, "x");
        else if (reading && reading[k] !== text[k]) mark(k, "d");
      }
      if (S.caret && S.caret.line === i) mark(S.caret.col, "c");
    }
    const rd = $(".reading", row);
    rd.textContent = "";
    rd.classList.toggle("reading-none", !reading);
    if (reading) {
      [...reading].forEach((ch, k) => {
        const span = el("span", "", ch);
        const cls = [];
        if (ch !== text[k]) cls.push("d");
        if (pv.confidences && pv.confidences[k] < LOW_CONFIDENCE) cls.push("lo");
        span.className = cls.join(" ");
        rd.append(span);
      });
      rd.title = "Model reading: click (or ⌥" + (i + 1) + ") to use it";
    } else {
      rd.textContent = pv
        ? ""
        : S.quad
          ? "Reading…"
          : modelsReady()
            ? "The model reading appears once the corners are placed"
            : "";
    }
    const len = $(".len", row);
    len.textContent = `${text.length}/${n}`;
    len.classList.toggle("bad", text.length !== n);
    row.classList.toggle("ok", !!reading && reading === text);
    row.classList.toggle("bad", !!reading && reading !== text);
    const marker = $(".crop-col", row);
    if (marker && pv) {
      const show = S.caret && S.caret.line === i;
      marker.hidden = !show;
      if (show) {
        const w = (pv.inner[1] - pv.inner[0]) / n;
        marker.style.left = `${(pv.inner[0] + S.caret.col * w) * 100}%`;
        marker.style.width = `${w * 100}%`;
      }
    }
  });
}

function setLine(i, value, caret) {
  pushUndo(true);
  S.lines[i] = value;
  const input = $(`.line[data-line="${i}"] input`, linesBox);
  if (input) {
    input.value = value;
    if (caret !== undefined) input.setSelectionRange(caret, caret);
  }
  markDirty();
  trackCaret(input);
  scheduleCheck();
  renderLayout();
  alignLines();
}

function typeInto(input, chars) {
  const i = Number(input.dataset.line);
  const v = input.value;
  const a = input.selectionStart;
  const b = input.selectionEnd;
  if (!chars) return;
  if (S.overwrite) {
    const repl = chars.length >= b - a ? chars : chars.padEnd(b - a, "<");
    setLine(i, v.slice(0, a) + repl + v.slice(a + repl.length), a + chars.length);
  } else {
    setLine(i, v.slice(0, a) + chars + v.slice(b), a + chars.length);
  }
}

function pasteLines(text) {
  const raw = text.toUpperCase().trim();
  const parts = raw.split(/[\r\n]+/).map(sanitize).filter(Boolean);
  let lines = null;
  if (parts.length >= 2 && parts.length <= 3) lines = parts;
  else {
    const flat = sanitize(raw.replace(/\s+/g, ""));
    const shape = { 88: [2, 44], 72: [2, 36], 90: [3, 30] }[flat.length];
    if (shape) lines = Array.from({ length: shape[0] }, (_, k) => flat.slice(k * shape[1], (k + 1) * shape[1]));
  }
  if (!lines) return false;
  pushUndo();
  const countChanged = lines.length !== S.lines.length;
  S.lines = lines;
  markDirty();
  renderLines();
  renderLayout();
  scheduleCheck();
  if (countChanged) schedulePreview();
  return true;
}

function bindEditor(input) {
  const i = Number(input.dataset.line);
  input.addEventListener("beforeinput", (e) => {
    const t = e.inputType;
    if (t === "insertText" || t === "insertReplacementText" || t === "insertCompositionText") {
      e.preventDefault();
      typeInto(input, sanitize(e.data || (e.dataTransfer && e.dataTransfer.getData("text/plain"))));
    } else if (t === "insertFromPaste" || t === "insertFromDrop") {
      e.preventDefault();
      const text = (e.dataTransfer && e.dataTransfer.getData("text/plain")) || e.data || "";
      if (!pasteLines(text)) typeInto(input, sanitize(text));
    } else if (t === "historyUndo" || t === "historyRedo") {
      e.preventDefault();
    } else if (t.startsWith("delete") && S.overwrite) {
      e.preventDefault();
      const v = input.value;
      const a = input.selectionStart;
      const b = input.selectionEnd;
      if (a !== b) setLine(i, v.slice(0, a) + "<".repeat(b - a) + v.slice(b), a);
      else if (t.includes("Backward") && a > 0) setLine(i, `${v.slice(0, a - 1)}<${v.slice(a)}`, a - 1);
      else if (t.includes("Forward") && a < v.length)
        setLine(i, `${v.slice(0, a)}<${v.slice(a + 1)}`, a);
    } else if (t.startsWith("delete")) {
      // insert mode: native deletion, then the input handler records the value
    } else if (t.startsWith("insert")) {
      e.preventDefault(); // line breaks and other insertions are not MRZ text
    }
  });
  input.addEventListener("input", () => {
    if (input.value !== S.lines[i]) setLine(i, sanitize(input.value), input.selectionStart);
  });
  input.addEventListener("keydown", (e) => {
    const lines = $$("input", linesBox);
    if (e.key === "ArrowUp" || e.key === "ArrowDown") {
      e.preventDefault();
      const target = lines[i + (e.key === "ArrowUp" ? -1 : 1)];
      if (target) focusLine(Number(target.dataset.line), input.selectionStart);
    } else if (e.key === "Enter" && !(e.metaKey || e.ctrlKey)) {
      e.preventDefault();
      if (i + 1 < lines.length) focusLine(i + 1, 0);
      else save("done");
    } else if (e.key === "Escape") {
      e.preventDefault();
      input.blur();
    } else if (e.key === "Insert") {
      e.preventDefault();
      toggleOverwrite();
    }
  });
  for (const ev of ["keyup", "click", "focus", "select"]) input.addEventListener(ev, () => trackCaret(input));
  input.addEventListener("blur", () => {
    S.caret = null;
    decorateLines();
  });
}

function trackCaret(input) {
  if (!input || document.activeElement !== input) return;
  S.caret = { line: Number(input.dataset.line), col: input.selectionStart };
  decorateLines();
}

function focusLine(i, col) {
  const input = $(`.line[data-line="${i}"] input`, linesBox);
  if (!input) return;
  input.focus();
  const c = clamp(col === undefined ? 0 : col, 0, input.value.length);
  input.setSelectionRange(c, c);
  trackCaret(input);
  input.closest(".line").scrollIntoView({ block: "nearest" });
}

function firstProblem() {
  const bad = S.check && S.check.checks ? S.check.checks.find((c) => !c.ok) : null;
  for (let i = 0; i < S.lines.length; i++) {
    const pv = S.preview && S.preview.lines[i];
    if (pv && pv.reading) {
      const k = [...S.lines[i]].findIndex((ch, j) => ch !== pv.reading[j]);
      if (k >= 0) return [i, k];
    }
  }
  return bad ? [bad.line, bad.col] : [0, 0];
}

function useReading(i) {
  const pv = S.preview && S.preview.lines[i];
  if (!pv || !pv.reading) return;
  setLine(i, pv.reading);
  decorateLines();
}
function useAllReadings() {
  if (!S.preview || !S.preview.lines.some((l) => l.reading)) {
    hint("No model reading yet");
    return;
  }
  pushUndo();
  S.preview.lines.forEach((l, i) => {
    if (l.reading) S.lines[i] = l.reading;
  });
  markDirty();
  renderLines();
  renderLayout();
  scheduleCheck();
}
function revertToLabel() {
  if (!S.detail) return;
  pushUndo();
  const countChanged = S.detail.label.length !== S.lines.length;
  S.lines = S.detail.label.length ? [...S.detail.label] : blankLines("TD3");
  markDirty();
  renderLines();
  renderLayout();
  scheduleCheck();
  if (countChanged) schedulePreview();
}
const blankLines = (name) => Array.from({ length: LAYOUTS[name][0] }, () => "<".repeat(LAYOUTS[name][1]));

function setLayout(name) {
  if (layoutOf(S.lines) === name) return;
  pushUndo();
  const [n, w] = LAYOUTS[name];
  const lines = [];
  for (let k = 0; k < n; k++) lines.push((S.lines[k] || "").slice(0, w).padEnd(w, "<"));
  const countChanged = n !== S.lines.length;
  S.lines = lines;
  markDirty();
  renderLines();
  renderLayout();
  scheduleCheck();
  if (countChanged) schedulePreview();
}
function cycleLayout() {
  const names = Object.keys(LAYOUTS);
  const cur = names.indexOf(layoutOf(S.lines));
  setLayout(names[(cur + 1) % names.length]);
}
function renderLayout() {
  const name = layoutOf(S.lines);
  $$("#layout button").forEach((b) => b.classList.toggle("on", b.dataset.value === name));
}

function toggleOverwrite() {
  S.overwrite = !S.overwrite;
  const mode = $("#mode");
  mode.textContent = S.overwrite ? "Overwrite" : "Insert";
  mode.classList.toggle("insert", !S.overwrite);
}

// --- preview and checks -----------------------------------------------------------------------
let previewSeq = 0;
async function runPreview() {
  const index = S.current;
  const seq = ++previewSeq;
  if (!S.quad || index < 0) {
    S.preview = null;
    renderLines();
    draw();
    return;
  }
  const n = clamp(S.lines.length || 2, 1, 3);
  try {
    const p = await api("POST", `items/${index}/preview`, { quad: S.quad, n_lines: n });
    if (seq !== previewSeq || index !== S.current) return;
    S.preview = p;
  } catch (err) {
    if (seq !== previewSeq) return;
    S.preview = null;
    hint(err.message);
  }
  const focused = document.activeElement;
  const caret =
    focused && focused.dataset && focused.dataset.line !== undefined
      ? [Number(focused.dataset.line), focused.selectionStart]
      : null;
  renderLines();
  if (caret) focusLine(...caret);
  draw();
}
const schedulePreview = debounce(runPreview, 140);

let checkSeq = 0;
async function runCheck() {
  const seq = ++checkSeq;
  try {
    const c = await api("POST", "check", { lines: S.lines });
    if (seq !== checkSeq) return;
    S.check = c;
  } catch (err) {
    S.check = null;
  }
  renderChecks();
  decorateLines();
}
const scheduleCheck = debounce(runCheck, 90);

function renderChecks() {
  const c = S.check;
  const validity = $("#validity");
  const ul = $("#checks");
  const dl = $("#fields");
  ul.textContent = "";
  dl.textContent = "";
  if (!c) return;
  const ok = c.valid;
  validity.className = `validity ${ok ? "ok" : "bad"}`;
  validity.innerHTML = `<span class="icon">${svg(ok ? "check-circle" : "x-circle")}</span>`;
  validity.append(
    el("span", "", c.error ? c.error : ok ? `Valid ${c.format} MRZ` : `${c.format}: check digits fail`),
  );
  if (c.error) {
    ul.append(el("li", "empty-note", "Fix the layout first"));
    return;
  }
  for (const chk of c.checks) {
    const li = el("li", chk.ok ? "ok" : "bad");
    li.innerHTML = `<span class="icon">${svg(chk.ok ? "check-circle" : "x-circle")}</span>`;
    li.append(el("span", "", CHECK_NAMES[chk.name] || chk.name));
    if (!chk.ok) li.append(el("span", "exp", `line ${chk.line + 1}:${chk.col + 1} → ${chk.expected}`));
    li.title = chk.ok ? "" : "Click to edit this check digit";
    li.addEventListener("click", () => focusLine(chk.line, chk.col));
    ul.append(li);
  }
  for (const [key, label] of FIELD_NAMES) {
    let v = c.fields[key] || "—";
    if ((key === "birth_date" || key === "expiry_date") && /^\d{6}$/.test(v))
      v = `${v.slice(0, 2)}-${v.slice(2, 4)}-${v.slice(4)}`;
    dl.append(el("dt", "", label), el("dd", "", v));
  }
}

// --- item loading -----------------------------------------------------------------------------
function loadImage(i) {
  if (!images.has(i)) {
    const img = new Image();
    img.decoding = "async";
    img.src = imageUrl(i);
    images.set(i, img);
  }
  const img = images.get(i);
  return img.decode().then(
    () => img,
    (err) => {
      images.delete(i);
      throw err;
    },
  );
}
function trimImages(keep) {
  for (const k of [...images.keys()]) if (!keep.includes(k)) images.delete(k);
}

function renderQuadSource() {
  const badge = $("#quad-source");
  const labels = {
    saved: ["Saved corners", "saved"],
    csv: ["Corners from CSV", ""],
    detector: [
      S.suggestion && S.suggestion.cer != null
        ? `Proposed · label CER ${(S.suggestion.cer * 100).toFixed(1)}%`
        : "Proposed by detector",
      "detector",
    ],
  };
  const entry = S.dirty && S.quadSource === "manual" ? ["Edited", ""] : labels[S.quadSource];
  badge.hidden = !entry || !S.quad;
  if (entry) {
    badge.textContent = entry[0];
    badge.className = `badge ${entry[1]}`;
  }
}

function renderHeader() {
  const d = S.detail;
  const it = S.items[S.current];
  $("#name").textContent = d ? d.name : "—";
  const pos = S.visible.indexOf(S.current);
  $("#sub").textContent = d
    ? `${d.width} × ${d.height} px · ${pos + 1} of ${fmtInt(S.visible.length)}`
    : "";
  const status = it ? it.status : "todo";
  const pill = $("#status-pill");
  pill.textContent = { todo: "To Do", done: "Done", flagged: "Flagged", excluded: "Excluded" }[status];
  pill.className = `pill ${status}`;
  const a = d && d.annotation;
  $("#status-time").textContent = a && a.updated ? new Date(a.updated).toLocaleString() : "";
  $("#reset").hidden = !a;
  $("#split").textContent = d ? d.split : "";
  $("#split").className = `split-tag split-${d ? d.split : "unassigned"}`;
  const sib = $("#siblings");
  sib.textContent = "";
  $("#photos").textContent = d ? (d.siblings.length ? `${d.siblings.length + 1} of this document` : "1") : "";
  if (d)
    d.siblings.slice(0, 24).forEach((k) => {
      const b = el("button", "", `#${k + 1}`);
      b.title = S.items[k].name;
      b.addEventListener("click", () => select(k));
      sib.append(b);
    });
  $("#capture").value = S.capture;
}

async function select(i, { force = false } = {}) {
  if (i === S.current && S.detail && !force) return;
  if (S.dirty && !force) {
    const choice = await ask("Save this review?", "You changed the corners or the text.", [
      { label: "Save as Done", value: "save", primary: true },
      { label: "Don't Save", value: "discard", destructive: true },
      { label: "Cancel", value: "cancel", cancel: true },
    ]);
    if (choice === "cancel") return;
    if (choice === "save" && !(await save("done", { advance: false }))) return;
  }
  const seq = ++S.loadSeq;
  S.current = i;
  S.dirty = false;
  applyFilter();
  scrollToCurrent();
  $("#spinner").hidden = false;
  let d;
  try {
    d = await api("GET", `items/${i}`);
  } catch (err) {
    $("#spinner").hidden = true;
    hint(err.message, 5000);
    return;
  }
  if (seq !== S.loadSeq) return;
  const a = d.annotation;
  S.detail = d;
  S.lines = a && a.lines.length ? [...a.lines] : d.label.length ? [...d.label] : blankLines("TD3");
  S.capture = (a && a.capture) || d.capture;
  S.quad = clone((a && a.mrz_quad) || d.csv_quad);
  S.quadSource = a && a.mrz_quad ? "saved" : d.csv_quad ? "csv" : null;
  S.suggestion = null;
  S.undo = [];
  S.redo = [];
  S.selected = -1;
  S.preview = null;
  S.check = null;
  S.caret = null;
  setTool("adjust");
  renderHeader();
  renderQuadSource();
  renderLayout();
  renderLines();
  runCheck();
  try {
    S.img = await loadImage(i);
  } catch (err) {
    S.img = null;
    hint("The image could not be loaded", 5000);
  }
  if (seq !== S.loadSeq) return;
  $("#spinner").hidden = true;
  fit();
  updateStageHint();
  if (S.quad) runPreview();
  else if (modelsReady()) suggest(false);
  setTimeout(() => prefetch(seq), 250);
}

function neighbour(step) {
  const pos = S.visible.indexOf(S.current);
  const next = S.visible[pos + step];
  return next === undefined ? -1 : next;
}
function prefetch(seq) {
  if (seq !== S.loadSeq) return;
  const next = neighbour(1);
  const prev = neighbour(-1);
  trimImages([S.current, next, prev]);
  if (next >= 0) {
    loadImage(next).catch(() => {});
    const it = S.items[next];
    if (modelsReady() && !it.quad) api("POST", `items/${next}/suggest`).catch(() => {});
  }
}

function go(step) {
  const next = neighbour(step);
  if (next >= 0) select(next);
  else hint(step > 0 ? "This is the last image in the list" : "This is the first image in the list");
}
function nextTodo() {
  const q = S.query.trim().toLowerCase();
  const n = S.items.length;
  for (let k = 1; k <= n; k++) {
    const it = S.items[(S.current + k) % n];
    if (it.status === "todo" && inScope(it, q)) return select(it.i);
  }
  hint("Every image in this selection is reviewed 🎉", 3500);
}

async function suggest(manual) {
  const index = S.current;
  if (!modelsReady()) {
    if (manual) hint("The baseline models are not loaded");
    return;
  }
  $("#spinner").hidden = false;
  let r;
  try {
    r = await api("POST", `items/${index}/suggest`);
  } catch (err) {
    r = { quad: null, reason: err.message };
  }
  $("#spinner").hidden = true;
  if (index !== S.current) return;
  if (!r.quad) {
    hint(r.reason ? `No proposal: ${r.reason}` : "No proposal", 3500);
    updateStageHint();
    return;
  }
  if (S.quad && !manual) return;
  if (manual) pushUndo();
  S.suggestion = r;
  S.quad = r.quad;
  S.quadSource = "detector";
  if (manual) markDirty();
  renderQuadSource();
  updateStageHint();
  runPreview();
  draw();
}

// --- saving -----------------------------------------------------------------------------------
function markDirty() {
  S.dirty = true;
  renderQuadSource();
}

async function save(status, { advance = true, reason = null } = {}) {
  const index = S.current;
  if (index < 0 || !S.detail) return false;
  if (status === "done") {
    const layout = layoutOf(S.lines);
    if (!layout) {
      await ask("The MRZ layout is incomplete", "Every line must have the length of its layout (TD3 2 × 44, TD2 2 × 36, TD1 3 × 30).", [
        { label: "OK", value: "ok", primary: true, cancel: true },
      ]);
      return false;
    }
    if (!S.quad) {
      const c = await ask(
        "No MRZ corners",
        "Without corners, the lines are located by the baseline models during prepare, and the image cannot train the detector.",
        [
          { label: "Place Corners", value: "cancel", primary: true, cancel: true },
          { label: "Save Text Only", value: "save" },
        ],
      );
      if (c !== "save") return false;
    }
    if (S.check && !S.check.valid) {
      const c = await ask(
        "Check digits don't match",
        "Type the MRZ exactly as printed. Genuinely wrong check digits are rare: compare the highlighted characters with the crop.",
        [
          { label: "Keep Editing", value: "cancel", primary: true, cancel: true },
          { label: "Save Anyway", value: "save" },
        ],
      );
      if (c !== "save") {
        const [line, col] = firstProblem();
        focusLine(line, col);
        return false;
      }
    }
  }
  let r;
  try {
    r = await api("PUT", `items/${index}/annotation`, {
      status,
      mrz_quad: S.quad && S.quad.map((p) => p.map((v) => Math.round(v * 100) / 100)),
      lines: S.lines,
      capture: S.capture,
      reason,
    });
  } catch (err) {
    await ask("Not saved", err.message, [{ label: "OK", value: "ok", primary: true, cancel: true }]);
    return false;
  }
  const it = S.items[index];
  it.status = status;
  it.quad = !!S.quad;
  it.lines = S.lines.length;
  it.width = S.lines[0] ? S.lines[0].length : 0;
  S.summary = r.summary;
  if (index === S.current) {
    S.detail.annotation = r.annotation;
    S.dirty = false;
    if (S.quad) S.quadSource = "saved";
    renderQuadSource();
    renderHeader();
    draw();
  }
  renderSummary();
  hud({ done: "Saved", flagged: "Flagged", excluded: "Excluded" }[status], status === "done" ? "check" : status === "flagged" ? "flag" : "slash");
  if (advance && index === S.current) {
    const next = neighbour(1);
    applyFilter();
    if (next >= 0) await select(next, { force: true });
    else nextTodo();
  } else applyFilter();
  return true;
}

async function resetReview() {
  const c = await ask("Remove this review?", "The image goes back to To Do; the CSV row is used unchanged.", [
    { label: "Remove", value: "ok", destructive: true },
    { label: "Cancel", value: "cancel", primary: true, cancel: true },
  ]);
  if (c !== "ok") return;
  const r = await api("DELETE", `items/${S.current}/annotation`);
  S.items[S.current].status = "todo";
  S.items[S.current].quad = false;
  S.summary = r.summary;
  renderSummary();
  await select(S.current, { force: true });
}

// --- exclusion menu ---------------------------------------------------------------------------
const menu = $("#exclude-menu");
function openExcludeMenu() {
  const b = $("#exclude").getBoundingClientRect();
  menu.hidden = false;
  const m = menu.getBoundingClientRect();
  menu.style.left = `${Math.max(8, b.right - m.width)}px`;
  menu.style.top = `${b.top - m.height - 6}px`;
  $("button", menu).focus();
}
const closeMenu = () => {
  menu.hidden = true;
};
$$("button", menu).forEach((b) =>
  b.addEventListener("click", () => {
    closeMenu();
    save("excluded", { reason: b.dataset.reason });
  }),
);

// --- alert sheet, HUD, tooltips ---------------------------------------------------------------
let alertResolve = null;
let alertButtons = [];
function ask(title, text, buttons) {
  $("#alert-title").textContent = title;
  $("#alert-text").textContent = text;
  const box = $("#alert-buttons");
  box.textContent = "";
  alertButtons = buttons;
  buttons.forEach((b) => {
    const node = el("button", `btn${b.primary ? " btn-primary" : ""}${b.destructive ? " btn-destructive-text" : ""}`, b.label);
    node.addEventListener("click", () => closeAlert(b.value));
    box.append(node);
  });
  $("#alert").hidden = false;
  const primary = $(".btn-primary", box) || $("button", box);
  primary.focus();
  return new Promise((resolve) => {
    alertResolve = resolve;
  });
}
function closeAlert(value) {
  $("#alert").hidden = true;
  const resolve = alertResolve;
  alertResolve = null;
  if (resolve) resolve(value);
}

let hudTimer = 0;
function hud(text, iconName = "check") {
  const node = $("#hud");
  $("#hud-text").textContent = text;
  $(".icon", node).innerHTML = svg(iconName);
  node.hidden = true;
  void node.offsetWidth; // restart the animation
  node.hidden = false;
  clearTimeout(hudTimer);
  hudTimer = setTimeout(() => {
    node.hidden = true;
  }, 900);
}

let tipTimer = 0;
document.addEventListener("pointerover", (e) => {
  const target = e.target.closest && e.target.closest("[data-tip]");
  clearTimeout(tipTimer);
  const tip = $("#tooltip");
  tip.hidden = true;
  if (!target) return;
  tipTimer = setTimeout(() => {
    tip.textContent = target.dataset.tip;
    tip.hidden = false;
    const r = target.getBoundingClientRect();
    const t = tip.getBoundingClientRect();
    tip.style.left = `${clamp(r.left + r.width / 2 - t.width / 2, 6, innerWidth - t.width - 6)}px`;
    tip.style.top = `${r.bottom + 8 + t.height > innerHeight ? r.top - t.height - 8 : r.bottom + 8}px`;
  }, 600);
});

// --- keyboard ---------------------------------------------------------------------------------
const SHORTCUTS = [
  ["Review", [
    [["↵"], "Save as reviewed, next image"],
    [["⌘/Ctrl", "↵"], "Save and next, also while typing"],
    [["⌘/Ctrl", "S"], "Save, stay on this image"],
    [["F"], "Flag for later, next image"],
    [["X"], "Exclude… then 1–4 for the reason"],
    [["J"], "Next image"],
    [["K"], "Previous image"],
    [["↓", "↑"], "Next / previous (no corner selected)"],
    [["N"], "Next image still to do"],
    [["/"], "Search file names"],
  ]],
  ["Corners", [
    [["A"], "Propose corners with the detector"],
    [["D"], "Draw: click 4 corners, or drag a box"],
    [["V"], "Adjust tool"],
    [["R"], "Turn the reading direction 90°"],
    [["⇧", "R"], "Turn it 180° (upside-down MRZ)"],
    [["C"], "Select the next corner (⇧C previous)"],
    [["←↑→↓"], "Nudge corner 1 px (⇧ 10 px)"],
    [["⌥", "←↑→↓"], "Move the whole block"],
    [["⌫"], "Remove the corners"],
    [["Esc"], "Deselect, cancel drawing"],
  ]],
  ["Text", [
    [["E"], "Edit at the first difference"],
    [["1", "2", "3"], "Edit line 1, 2 or 3"],
    [["U"], "Use the model reading for all lines"],
    [["⌥", "1–3"], "Use the model reading for one line"],
    [["T"], "Cycle layout TD3 → TD2 → TD1"],
    [["↑", "↓"], "Previous / next line while typing"],
    [["↵"], "Next line; on the last line save"],
    [["Insert"], "Toggle overwrite / insert typing"],
    [["Space"], "Types the filler <"],
    [["Esc"], "Leave the text field"],
  ]],
  ["View", [
    [["Wheel"], "Zoom at the pointer"],
    [["Space", "drag"], "Pan (or drag the background)"],
    [["+", "−"], "Zoom in / out"],
    [["0"], "Fit the image"],
    [["M"], "Zoom to the MRZ block"],
    [["L"], "Show / hide the line boxes"],
    [["Z"], "Undo (⇧Z or ⌘⇧Z redo)"],
    [["?"], "This list"],
  ]],
];
function renderShortcuts() {
  const box = $("#shortcuts");
  for (const [group, rows] of SHORTCUTS) {
    const g = el("div", "sc-group");
    g.append(el("h3", "", group));
    for (const [keys, text] of rows) {
      const r = el("div", "sc");
      r.append(el("span", "", text));
      const k = el("span", "sc-keys");
      keys.forEach((key) => k.append(el("kbd", "", key)));
      r.append(k);
      g.append(r);
    }
    box.append(g);
  }
}
const openHelp = () => {
  $("#help").hidden = false;
  $("#help-close").focus();
};
const closeHelp = () => {
  $("#help").hidden = true;
};

function isEditing() {
  const a = document.activeElement;
  return a && (a.tagName === "INPUT" || a.tagName === "SELECT" || a.tagName === "TEXTAREA");
}

document.addEventListener("keydown", (e) => {
  const mod = e.metaKey || e.ctrlKey;
  const key = e.key;
  if (!$("#alert").hidden) {
    if (key === "Escape") {
      e.preventDefault();
      const cancel = alertButtons.find((b) => b.cancel);
      closeAlert(cancel ? cancel.value : "cancel");
    }
    return; // Enter activates the focused button
  }
  if (!$("#help").hidden) {
    if (key === "Escape" || key === "?" || key === "Enter") {
      e.preventDefault();
      closeHelp();
    }
    return;
  }
  if (!menu.hidden) {
    const reason = { 1: "no_mrz", 2: "unreadable", 3: "wrong_document", 4: "other" }[key];
    if (reason) {
      e.preventDefault();
      closeMenu();
      save("excluded", { reason });
    } else if (key === "Escape" || key === "x") {
      e.preventDefault();
      closeMenu();
    }
    return;
  }
  if (mod && key === "Enter") {
    e.preventDefault();
    save("done");
    return;
  }
  if (mod && key.toLowerCase() === "s") {
    e.preventDefault();
    save("done", { advance: false });
    return;
  }
  if (mod && key.toLowerCase() === "z") {
    e.preventDefault();
    if (e.shiftKey) redo();
    else undo();
    return;
  }
  if (mod && key.toLowerCase() === "y") {
    e.preventDefault();
    redo();
    return;
  }
  if (mod && key.toLowerCase() === "k") {
    e.preventDefault();
    $("#search").focus();
    return;
  }
  if (mod && key === "0") {
    e.preventDefault();
    fit();
    return;
  }
  if (e.altKey && /^Digit[1-3]$/.test(e.code)) {
    e.preventDefault();
    useReading(Number(e.code.slice(5)) - 1);
    return;
  }
  if (isEditing()) {
    if (key === "Escape") document.activeElement.blur();
    return;
  }
  const focused = document.activeElement;
  if (focused && focused.tagName === "BUTTON" && (key === "Enter" || key === " ")) return;
  if (mod) return;
  const step = e.shiftKey ? 10 : 1;
  const arrows = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
  if (arrows[key]) {
    e.preventDefault();
    if (S.quad && (S.selected >= 0 || e.altKey)) {
      const [dx, dy] = arrows[key];
      nudge(dx * step, dy * step, e.altKey);
    } else if (key === "ArrowDown") go(1);
    else if (key === "ArrowUp") go(-1);
    return;
  }
  const handlers = {
    Enter: () => save("done"),
    j: () => go(1),
    PageDown: () => go(1),
    k: () => go(-1),
    PageUp: () => go(-1),
    n: () => nextTodo(),
    f: () => save("flagged"),
    x: () => openExcludeMenu(),
    a: () => suggest(true),
    d: () => setTool("draw"),
    v: () => setTool("adjust"),
    r: () => rotateQuad(1),
    R: () => rotateQuad(2),
    c: () => cycleCorner(1),
    C: () => cycleCorner(-1),
    e: () => focusLine(...firstProblem()),
    1: () => focusLine(0, 0),
    2: () => focusLine(1, 0),
    3: () => focusLine(2, 0),
    u: () => useAllReadings(),
    t: () => cycleLayout(),
    l: () => toggleLines(),
    m: () => zoomToQuad(),
    0: () => fit(),
    "+": () => zoomCenter(1.25),
    "=": () => zoomCenter(1.25),
    "-": () => zoomCenter(0.8),
    z: () => undo(),
    Z: () => redo(),
    "/": () => $("#search").focus(),
    "?": () => openHelp(),
    Backspace: () => clearQuad(),
    Delete: () => clearQuad(),
    Escape: () => {
      if (S.tool === "draw") setTool("adjust");
      S.selected = -1;
      updateStageHint();
      draw();
    },
    Insert: () => toggleOverwrite(),
  };
  if (key === " ") {
    e.preventDefault();
    if (!S.space) {
      S.space = true;
      stage.classList.add("pan");
    }
    return;
  }
  const fn = handlers[key];
  if (fn) {
    e.preventDefault();
    fn();
  }
});
document.addEventListener("keyup", (e) => {
  if (e.key === " ") {
    S.space = false;
    stage.classList.remove("pan");
  }
});

function cycleCorner(step) {
  if (!S.quad) return;
  S.selected = S.selected < 0 ? (step > 0 ? 0 : 3) : (S.selected + step + 4) % 4;
  updateStageHint();
  draw();
}
function clearQuad() {
  if (!S.quad) return;
  pushUndo();
  S.quad = null;
  S.quadSource = null;
  S.preview = null;
  S.selected = -1;
  markDirty();
  renderLines();
  updateStageHint();
  draw();
}
function toggleLines() {
  S.showLines = !S.showLines;
  $("#toggle-lines").classList.toggle("on", S.showLines);
  draw();
}

// --- wiring -----------------------------------------------------------------------------------
function bindSegmented(id, onPick) {
  $$(`#${id} button`).forEach((b) => b.addEventListener("click", () => onPick(b.dataset.value)));
}

function init() {
  $$("[data-icon]").forEach((node) => {
    node.innerHTML = svg(node.dataset.icon);
  });
  readColors();
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    readColors();
    draw();
  });
  renderShortcuts();
  new ResizeObserver(resizeCanvas).observe(stage);
  new ResizeObserver(() => requestAnimationFrame(alignLines)).observe(linesBox);
  list.addEventListener("scroll", () => requestAnimationFrame(renderList));
  list.addEventListener("click", (e) => {
    const row = e.target.closest(".row");
    if (row) select(Number(row.dataset.i));
  });
  $("#search").addEventListener("input", (e) => {
    S.query = e.target.value;
    applyFilter();
  });
  $("#search").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && S.visible.length) {
      e.preventDefault();
      const first = S.visible.find((i) => i !== S.current) ?? S.visible[0];
      e.target.blur();
      select(first);
    }
  });
  $("#scope").addEventListener("change", (e) => {
    S.scope = e.target.value;
    applyFilter();
    e.target.blur();
  });
  $("#capture").addEventListener("change", (e) => {
    S.capture = e.target.value;
    markDirty();
    e.target.blur();
  });
  bindSegmented("filter", (v) => {
    S.filter = v;
    $$("#filter button").forEach((b) => b.classList.toggle("on", b.dataset.value === v));
    applyFilter();
    list.scrollTop = 0;
    renderList();
  });
  bindSegmented("tool", setTool);
  bindSegmented("layout", setLayout);
  $("#filter button").classList.add("on");
  $("#prev").addEventListener("click", () => go(-1));
  $("#next").addEventListener("click", () => go(1));
  $("#detect").addEventListener("click", () => suggest(true));
  $("#rotate").addEventListener("click", () => rotateQuad(1));
  $("#toggle-lines").addEventListener("click", toggleLines);
  $("#toggle-lines").classList.add("on");
  $("#zoom-in").addEventListener("click", () => zoomCenter(1.25));
  $("#zoom-out").addEventListener("click", () => zoomCenter(0.8));
  $("#zoom-fit").addEventListener("click", fit);
  $("#help-btn").addEventListener("click", openHelp);
  $("#help-close").addEventListener("click", closeHelp);
  $("#help").addEventListener("click", (e) => {
    if (e.target.id === "help") closeHelp();
  });
  $("#use-all").addEventListener("click", useAllReadings);
  $("#revert").addEventListener("click", revertToLabel);
  $("#mode").addEventListener("click", toggleOverwrite);
  $("#save").addEventListener("click", () => save("done"));
  $("#flag").addEventListener("click", () => save("flagged"));
  $("#exclude").addEventListener("click", openExcludeMenu);
  $("#reset").addEventListener("click", resetReview);
  // Buttons don't take focus on click (macOS): Enter and Space stay with the shortcuts.
  document.addEventListener("mousedown", (e) => {
    if (e.target.closest && e.target.closest("button")) e.preventDefault();
  });
  document.addEventListener("pointerdown", (e) => {
    if (!menu.hidden && !menu.contains(e.target) && e.target.closest("#exclude") === null) closeMenu();
  });
  window.addEventListener("beforeunload", (e) => {
    if (S.dirty) e.preventDefault();
  });
  load();
}

async function load() {
  const data = await api("GET", "items");
  S.items = data.items;
  S.summary = data.summary;
  renderSummary();
  applyFilter();
  if (!S.visible.length && S.items.length) {
    S.filter = "all";
    $$("#filter button").forEach((b) => b.classList.toggle("on", b.dataset.value === "all"));
    applyFilter();
  }
  $("#empty").hidden = S.items.length > 0;
  if (S.visible.length) select(S.visible[0]);
  pollModels();
}

async function pollModels() {
  if (!S.summary || S.summary.models !== "loading") return;
  await new Promise((r) => setTimeout(r, 2000));
  try {
    S.summary = await api("GET", "summary");
  } catch (err) {
    return;
  }
  renderSummary();
  if (modelsReady()) {
    hint("Baseline models ready: corners are proposed automatically", 3000);
    if (!S.quad && S.current >= 0) suggest(false);
    else if (S.quad) runPreview();
  }
  pollModels();
}

init();
