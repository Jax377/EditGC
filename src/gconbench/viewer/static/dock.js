// Bottom metrics dock: four views over the same per-cell scores, plus a
// persistent header. Reads the numeric helpers + run-wide stats from metrics.js
// and renders DOM tables + inline SVG (no framework, no chart library).
//
//   Scatter      appearance change (x) vs geometry inconsistency (y); the thesis
//                claim made spatial, with a labelled PRESERVED target quadrant.
//   Expectation  measured geometry composite vs each preset's expected_band.
//   Matrix       dense presets x metrics heatmap; dual-reference cells
//                (within-scene colour + absolute value + run-percentile tick).
//   Inspect      per-cell metric tape with dual-track gauges + a diff strip.
//
// Selection is global: a click anywhere resolves to a cell and routes through
// selectPreset, so the sidebar, viewport, footer and every dock view stay in
// lockstep. Clicking a metric that has a diagnostic layer drives the viewport.

import { state, currentScene, currentCell, cellKey } from "/static/viewer.js";
import { setLayer } from "/static/layers.js";
import { setMode } from "/static/modes.js";
import {
  CAT_COLOR, COMPOSITE_BANDS,
  badnessColor, badness, metricInfo, metricColumns, geometryMetrics,
  appearanceMetrics, rawValue, sceneRanges, fmtValue, selectByCell,
  ensureRunStats, runPercentile, geometryComposite, moreChanged, axisMaxFor,
} from "/static/metrics.js";

const VIEWS = ["scatter", "expect", "matrix", "inspect"];
const SVGNS = "http://www.w3.org/2000/svg";

// ----- dock UI state (persisted in localStorage) ----------------------------

const DEFAULTS = { view: "scatter", collapsed: false, height: 300, x: "dreamsim", y: "__composite__", scope: "scene" };
const ui = { ...DEFAULTS };
const expectSort = { key: "default" };
const matrixSort = { metric: null };
let lastInspectPid = null;

function load(k, fallback) {
  try { const v = localStorage.getItem(k); return v === null ? fallback : v; }
  catch { return fallback; }
}
function save(k, v) { try { localStorage.setItem(k, v); } catch { /* ignore */ } }

// ----- small DOM/SVG helpers ------------------------------------------------

function el(tag, cls, html) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (html !== undefined) e.innerHTML = html;
  return e;
}
function svg(tag, attrs) {
  const e = document.createElementNS(SVGNS, tag);
  if (attrs) for (const k in attrs) e.setAttribute(k, attrs[k]);
  return e;
}
function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function clamp01(x) { return x < 0 ? 0 : x > 1 ? 1 : x; }

// One shared, persistent <defs> for SVG fills (a hatch pattern + the badness
// ramp gradient). Per-chart defs would duplicate the ids `#hatch`/`#ramp`, and
// url(#id) resolves to the first match document-wide, fragile on re-render.
function ensureDefs() {
  if (document.getElementById("dock-defs")) return;
  const s = svg("svg", { id: "dock-defs", width: 0, height: 0, "aria-hidden": "true" });
  s.style.position = "absolute";
  const defs = svg("defs");
  const hatch = svg("pattern", { id: "dock-hatch", width: 5, height: 5, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" });
  hatch.appendChild(svg("rect", { width: 5, height: 5, fill: "#1c1f26" }));
  hatch.appendChild(svg("line", { x1: 0, y1: 0, x2: 0, y2: 5, stroke: "#3a3f4a", "stroke-width": 2 }));
  defs.appendChild(hatch);
  const ramp = svg("linearGradient", { id: "dock-ramp", x1: 0, y1: 0, x2: 1, y2: 0 });
  for (const [off, col] of [[0, "#6fbf73"], [0.5, "#d8a341"], [1, "#d96363"]]) {
    ramp.appendChild(svg("stop", { offset: off, "stop-color": col, "stop-opacity": 0.35 }));
  }
  defs.appendChild(ramp);
  s.appendChild(defs);
  document.body.appendChild(s);
}

// ----- shared tooltip -------------------------------------------------------

let tipEl = null;
function tip() {
  if (!tipEl) {
    tipEl = el("div", "dock-tooltip");
    tipEl.hidden = true;
    document.body.appendChild(tipEl);
  }
  return tipEl;
}
function showTip(html, ev) {
  const t = tip();
  t.innerHTML = html;
  t.hidden = false;
  const pad = 14;
  let x = ev.clientX + pad, y = ev.clientY + pad;
  const r = t.getBoundingClientRect();
  if (x + r.width > window.innerWidth) x = ev.clientX - r.width - pad;
  if (y + r.height > window.innerHeight) y = ev.clientY - r.height - pad;
  t.style.left = `${Math.max(4, x)}px`;
  t.style.top = `${Math.max(4, y)}px`;
}
function hideTip() { if (tipEl) tipEl.hidden = true; }
function bindTip(node, htmlFn) {
  node.addEventListener("mousemove", (e) => showTip(htmlFn(), e));
  node.addEventListener("mouseleave", hideTip);
}

// ----- metric / layer helpers ----------------------------------------------

function firstLayerKey(cell, metric) {
  return (cell.available_layers || []).find((k) => k.startsWith(metric + "/")) || null;
}
function selectAndMaybeLayer(cell, metric) {
  selectByCell(cell);
  if (metric) {
    const key = firstLayerKey(cell, metric);
    if (key) setLayer(key);
  }
}
function okCells(scene) { return scene.cells.filter((c) => c.status === "ok"); }

// Composite verdict against the preset's expected_band (Expectation logic,
// reused by the collapsed header summary).
function verdictFor(cell) {
  const comp = geometryComposite(cell).value;
  const band = (state.manifest.preset_meta[cell.preset_name] || {}).expected_band || "";
  const win = COMPOSITE_BANDS[band];
  if (comp === null || !win) return { cls: "", label: "-" };
  if (comp < win[0]) return { cls: "below", label: "below" };
  if (comp > win[1]) return { cls: "above", label: "above" };
  return { cls: "in", label: "in band" };
}

// ----- public entry points --------------------------------------------------

export function initDock() {
  ui.view = VIEWS.includes(load("gcon.dock.view")) ? load("gcon.dock.view") : DEFAULTS.view;
  ui.collapsed = load("gcon.dock.collapsed") === "1";
  ui.height = Math.max(132, Math.min(parseInt(load("gcon.dock.h"), 10) || DEFAULTS.height, Math.round(window.innerHeight * 0.62)));
  ui.x = load("gcon.scatter.x", DEFAULTS.x);
  ui.y = load("gcon.scatter.y", DEFAULTS.y);
  ui.scope = load("gcon.scatter.scope", DEFAULTS.scope);

  const dock = document.getElementById("metrics-dock");
  const body = document.getElementById("dock-body");
  body.style.height = `${ui.height}px`;
  dock.classList.toggle("collapsed", ui.collapsed);

  for (const btn of document.querySelectorAll("#dock-tabs button")) {
    btn.addEventListener("click", () => setDockView(btn.dataset.view));
  }
  document.getElementById("dock-collapse").addEventListener("click", toggleDock);
  ensureDefs();
  wireResize();
  applyTabHighlight();
  // Persisted height/collapse may differ from the CSS default the canvas was
  // first sized against; refit the viewport once.
  reflowViewport();
}

export function setDockView(view) {
  if (!VIEWS.includes(view)) return;
  ui.view = view;
  save("gcon.dock.view", view);
  if (ui.collapsed) { ui.collapsed = false; save("gcon.dock.collapsed", "0"); document.getElementById("metrics-dock").classList.remove("collapsed"); reflowViewport(); }
  applyTabHighlight();
  renderDock();
}

export function toggleDock() {
  ui.collapsed = !ui.collapsed;
  save("gcon.dock.collapsed", ui.collapsed ? "1" : "0");
  document.getElementById("metrics-dock").classList.toggle("collapsed", ui.collapsed);
  reflowViewport();
  renderDock();
}

function applyTabHighlight() {
  for (const btn of document.querySelectorAll("#dock-tabs button")) {
    btn.classList.toggle("active", btn.dataset.view === ui.view);
  }
}

// The viewport canvas backing store is sized off the host rect; nudging the
// existing window-resize handler refits it when the dock grows/shrinks.
let reflowPending = false;
function reflowViewport() {
  if (reflowPending) return;
  reflowPending = true;
  requestAnimationFrame(() => { reflowPending = false; window.dispatchEvent(new Event("resize")); });
}

function wireResize() {
  const handle = document.getElementById("dock-resize");
  const body = document.getElementById("dock-body");
  let startY = 0, startH = 0, dragging = false;
  handle.addEventListener("pointerdown", (e) => {
    dragging = true; startY = e.clientY; startH = body.getBoundingClientRect().height;
    handle.classList.add("dragging");
    handle.setPointerCapture(e.pointerId);
    e.preventDefault();
  });
  handle.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    const maxH = Math.round(window.innerHeight * 0.62);
    ui.height = Math.max(132, Math.min(startH + (startY - e.clientY), maxH));
    body.style.height = `${ui.height}px`;
    reflowViewport();
    renderDock();
  });
  const end = (e) => {
    if (!dragging) return;
    dragging = false; handle.classList.remove("dragging");
    try { handle.releasePointerCapture(e.pointerId); } catch { /* */ }
    save("gcon.dock.h", String(ui.height));
  };
  handle.addEventListener("pointerup", end);
  handle.addEventListener("pointercancel", end);
}

export function renderDock() {
  const dock = document.getElementById("metrics-dock");
  if (!dock || !state.manifest) return;
  ensureRunStats();
  renderHeader();
  if (ui.collapsed) return;

  const cols = metricColumns();
  const empty = document.getElementById("metrics-empty");
  if (cols.length === 0) {
    empty.hidden = false;
    for (const v of VIEWS) document.getElementById("view-" + v).hidden = true;
    return;
  }
  empty.hidden = true;
  for (const v of VIEWS) document.getElementById("view-" + v).hidden = v !== ui.view;
  renderActiveView();
}

function renderActiveView() {
  const root = document.getElementById("view-" + ui.view);
  if (!root) return;
  if (ui.view === "scatter") renderScatter(root);
  else if (ui.view === "expect") renderExpectation(root);
  else if (ui.view === "matrix") renderMatrix(root);
  else if (ui.view === "inspect") renderInspect(root);
}

// ----- header ---------------------------------------------------------------

function renderHeader() {
  const fidEl = document.getElementById("dock-fid");
  const set = state.manifest.set_metrics || {};
  const fid = set.clean_fid;
  if (fid && !fid.skipped && typeof fid.value === "number" && Number.isFinite(fid.value)) {
    fidEl.textContent = `FID ${fid.value.toFixed(1)}`;
  } else {
    fidEl.textContent = "FID -";
  }

  const sumEl = document.getElementById("dock-summary");
  const cell = currentCell();
  if (!ui.collapsed || !cell || cell.status !== "ok") { sumEl.innerHTML = ""; return; }
  const cat = (state.manifest.preset_meta[cell.preset_name] || {}).category || "";
  const appM = appearanceMetrics().includes("dreamsim") ? "dreamsim" : appearanceMetrics()[0];
  const appV = appM ? fmtValue(rawValue(cell, appM), metricInfo(appM)?.unit || "") : "-";
  const comp = geometryComposite(cell);
  const v = verdictFor(cell);
  sumEl.innerHTML =
    `<span class="cat-dot ${esc(cat)}"></span>` +
    `<span>${esc(cell.preset_name)}</span>` +
    `<span class="tt-k">app</span> ${esc(appV)}` +
    `<span class="tt-k">g</span> ${comp.value === null ? "-" : comp.value.toFixed(2)} (${comp.k}/${comp.total})` +
    `<span class="verdict ${v.cls}">${v.label}</span>`;
}

// ----- Scatter --------------------------------------------------------------

function renderScatter(root) {
  const scene = currentScene();
  const appM = appearanceMetrics();
  const geoM = geometryMetrics();
  if (appM.length === 0) { root.innerHTML = `<div class="dock-empty">no appearance metric in this run</div>`; return; }
  if (geoM.length === 0) { root.innerHTML = `<div class="dock-empty">no geometry metric in this run</div>`; return; }
  if (!appM.includes(ui.x)) ui.x = appM.includes("dreamsim") ? "dreamsim" : appM[0];
  if (ui.y !== "__composite__" && !geoM.includes(ui.y)) ui.y = "__composite__";

  root.innerHTML = "";
  const wrap = el("div", "scatter-wrap");

  // controls
  const ctl = el("div", "dock-controls");
  const seg = el("div", "dock-seg");
  for (const s of ["scene", "run"]) {
    const b = el("button", ui.scope === s ? "active" : "", s);
    b.addEventListener("click", () => { ui.scope = s; save("gcon.scatter.scope", s); renderScatter(root); });
    seg.appendChild(b);
  }
  ctl.appendChild(seg);
  ctl.appendChild(axisSelect("X (appearance change)", appM, ui.x, false, (m) => { ui.x = m; save("gcon.scatter.x", m); renderScatter(root); }));
  ctl.appendChild(axisSelect("Y (geometry)", geoM, ui.y, true, (m) => { ui.y = m; save("gcon.scatter.y", m); renderScatter(root); }));
  wrap.appendChild(ctl);

  const svgEl = svg("svg", { class: "scatter-svg", preserveAspectRatio: "none" });
  wrap.appendChild(svgEl);

  const legend = el("div", "scatter-legend");
  wrap.appendChild(legend);
  root.appendChild(wrap);

  // dims (after layout)
  const W = svgEl.clientWidth, H = svgEl.clientHeight;
  if (W < 60 || H < 60) { requestAnimationFrame(() => { if (ui.view === "scatter") renderScatter(root); }); return; }
  svgEl.setAttribute("viewBox", `0 0 ${W} ${H}`);

  const isComposite = ui.y === "__composite__";
  const xInfo = metricInfo(ui.x);
  const yInfo = isComposite ? null : metricInfo(ui.y);
  const xMax = axisMaxFor(ui.x) || 1;
  const yMax = isComposite ? 1 : (axisMaxFor(ui.y) || 1);

  const mL = 42, mR = 16, mT = 14, mB = 26;
  const x0 = mL, x1 = W - mR, yTop = mT, yBot = H - mB;

  const cells = ui.scope === "run"
    ? state.manifest.scenes.flatMap((s) => s.cells.filter((c) => c.status === "ok").map((c) => ({ cell: c, scene: s })))
    : okCells(scene).map((c) => ({ cell: c, scene }));

  // value extractors
  const xv = (c) => moreChanged(ui.x, rawValue(c, ui.x));
  const yv = (c) => isComposite ? geometryComposite(c).value : moreChanged(ui.y, rawValue(c, ui.y));

  let noX = 0, noYpts = [];
  const pts = [];
  for (const { cell, scene: sc } of cells) {
    const x = xv(cell);
    if (x === null) { noX += 1; continue; }
    const y = yv(cell);
    if (y === null) { noYpts.push({ cell, sc, x }); continue; }
    pts.push({ cell, sc, x, y });
  }
  const gutterH = noYpts.length ? 12 : 0;
  const yBase = yBot - gutterH;
  const px = (x) => x0 + clamp01(x / xMax) * (x1 - x0);
  const py = (y) => yTop + (1 - clamp01(y / yMax)) * (yBase - yTop);

  // axes
  svgEl.appendChild(svg("line", { class: "axis-line", x1: x0, y1: yBot, x2: x1, y2: yBot }));
  svgEl.appendChild(svg("line", { class: "axis-line", x1: x0, y1: yTop, x2: x0, y2: yBot }));

  // quadrant cross + PRESERVED wash, when the run is big enough to be stable
  const rs = ensureRunStats();
  if (rs._okCells >= 6) {
    const xMedV = moreChanged(ui.x, rs[ui.x]?.p50);
    const yMedV = isComposite ? rs._composite.p50 : rs[ui.y]?.p50;
    if (xMedV !== null && xMedV !== undefined && yMedV !== null && yMedV !== undefined) {
      const xm = px(xMedV), ym = py(yMedV);
      svgEl.appendChild(svg("rect", { class: "quad-wash", x: xm, y: ym, width: Math.max(0, x1 - xm), height: Math.max(0, yBase - ym) }));
      svgEl.appendChild(svg("line", { class: "quad-line", x1: xm, y1: yTop, x2: xm, y2: yBase }));
      svgEl.appendChild(svg("line", { class: "quad-line", x1: x0, y1: ym, x2: x1, y2: ym }));
      addText(svgEl, x1 - 4, yTop + 9, "broke geometry", { "text-anchor": "end", class: "quad-label" });
      addText(svgEl, x1 - 4, yBase - 4, "PRESERVED: changed look, kept geometry", { "text-anchor": "end", class: "quad-label" });
      addText(svgEl, x0 + 4, yTop + 9, "weak edit", { class: "quad-label" });
    }
  }

  if (gutterH) svgEl.appendChild(svg("rect", { class: "noy-gutter", x: x0, y: yBase, width: x1 - x0, height: gutterH }));

  const sel = currentCell();
  const drawDot = (p, inGutter) => {
    const cat = (state.manifest.preset_meta[p.cell.preset_name] || {}).category || "";
    const cx = px(p.x);
    const cy = inGutter ? yBase + gutterH / 2 : py(p.y);
    const isSel = p.cell === sel;
    const yb = inGutter ? null : (isComposite ? clamp01(p.y) : clamp01(p.y / yMax));
    const dim = ui.scope === "run" && p.sc !== scene;
    const g = svg("g", { class: "dot" });
    g.style.opacity = dim ? "0.35" : "1";
    if (isSel) g.appendChild(svg("circle", { cx, cy, r: 8, fill: "none", stroke: "#e7e9ee", "stroke-width": 1.2 }));
    g.appendChild(svg("circle", {
      cx, cy, r: isSel ? 6 : 4,
      fill: CAT_COLOR[cat] || "#9c9c9c",
      stroke: inGutter ? "#4a4f5b" : badnessColor(yb), "stroke-width": 1.6,
    }));
    if (p.x >= xMax) addText(g, cx - 6, cy + 3, "+", { class: "quad-label", "text-anchor": "end" });
    g.addEventListener("click", () => selectByCell(p.cell));
    bindTip(g, () => dotTip(p.cell, p.x, inGutter ? null : p.y, isComposite, xInfo, yInfo));
    svgEl.appendChild(g);
  };
  for (const p of pts) drawDot(p, false);
  for (const p of noYpts) drawDot(p, true);

  // axis labels + extents
  addText(svgEl, (x0 + x1) / 2, H - 4, `${xInfo.label}  (more changed →)`, { "text-anchor": "middle" });
  addText(svgEl, x0 - 4, yBot + 10, "0", { "text-anchor": "end" });
  addText(svgEl, x1, yBot + 10, fmtValue(xMax, ""), { "text-anchor": "end" });
  const yLabel = svg("text", { x: 12, y: (yTop + yBot) / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${(yTop + yBot) / 2})` });
  yLabel.textContent = isComposite ? "geometry inconsistency (0..1)" : `${yInfo.label} (${yInfo.unit || "native"})`;
  svgEl.appendChild(yLabel);
  addText(svgEl, x0 - 4, yTop + 4, isComposite ? "1.0" : fmtValue(yMax, ""), { "text-anchor": "end" });

  legend.innerHTML =
    `<span class="lg"><span class="cat-dot calibration"></span>calibration</span>` +
    `<span class="lg"><span class="cat-dot preserving"></span>preserving</span>` +
    `<span class="lg"><span class="cat-dot changing"></span>changing</span>` +
    `<span class="lg">ring = geometry badness</span>` +
    (isComposite ? `<span class="lg">y = mean of run-normalized geometry metrics</span>` : "") +
    (noX ? `<span class="lg">${noX} no-X</span>` : "") +
    (noYpts.length ? `<span class="lg">${noYpts.length} no-Y (gutter)</span>` : "");
}

function axisSelect(label, metrics, current, geometry, onChange) {
  const wrap = el("label", "", `${esc(label)} `);
  const sel = el("select");
  if (geometry) {
    const ordered = ["met3r_consistency", ...metrics.filter((m) => m !== "met3r_consistency")].filter((m) => metrics.includes(m));
    const o = el("option", "", "composite (all geometry)"); o.value = "__composite__"; sel.appendChild(o);
    for (const m of ordered) {
      const opt = el("option", "", esc(metricInfo(m)?.label || m) + (m === "met3r_consistency" ? " (thesis)" : ""));
      opt.value = m; sel.appendChild(opt);
    }
  } else {
    for (const m of metrics) { const opt = el("option", "", esc(metricInfo(m)?.label || m)); opt.value = m; sel.appendChild(opt); }
  }
  sel.value = current;
  sel.addEventListener("change", () => onChange(sel.value));
  wrap.appendChild(sel);
  return wrap;
}

function dotTip(cell, x, y, isComposite, xInfo, yInfo) {
  const band = (state.manifest.preset_meta[cell.preset_name] || {}).expected_band || "-";
  const cat = (state.manifest.preset_meta[cell.preset_name] || {}).category || "-";
  let yLine;
  if (y === null) yLine = `<span class="tt-k">y</span> (no geometry metric)`;
  else if (isComposite) { const c = geometryComposite(cell); yLine = `<span class="tt-k">geometry</span> ${c.value.toFixed(2)} (${c.k}/${c.total} metrics)`; }
  else yLine = `<span class="tt-k">${esc(yInfo.label)}</span> ${fmtValue(rawValue(cell, ui.y), yInfo.unit)}`;
  return `<div class="tt-head">${esc(cell.preset_name)}</div>` +
    `<span class="tt-k">category</span> ${esc(cat)} · <span class="tt-k">band</span> ${esc(band)}<br>` +
    `<span class="tt-k">${esc(xInfo.label)}</span> ${fmtValue(rawValue(cell, ui.x), xInfo.unit)}<br>${yLine}`;
}

function addText(parent, x, y, str, attrs) {
  const t = svg("text", { x, y, ...(attrs || {}) });
  t.textContent = str;
  parent.appendChild(t);
  return t;
}

// ----- Expectation ----------------------------------------------------------

function renderExpectation(root) {
  const scene = currentScene();
  const geoM = geometryMetrics();
  if (geoM.length === 0) { root.innerHTML = `<div class="dock-empty">expectation needs a geometry metric; none in this run</div>`; return; }
  const cells = okCells(scene);
  if (cells.length === 0) { root.innerHTML = `<div class="dock-empty">no generations in this scene</div>`; return; }

  const sig = `${scene.item_id}|${expectSort.key}`;
  if (root._sig === sig) { markSelectedRow(root); return; }
  root._sig = sig;
  root.innerHTML = "";

  const BAND_SEV = { none: 0, small: 1, moderate: 2, large: 3 };
  let rows = cells.map((c) => ({ cell: c, meta: state.manifest.preset_meta[c.preset_name] || {} }));
  if (expectSort.key === "band") {
    rows = rows.slice().sort((a, b) => (BAND_SEV[b.meta.expected_band] ?? -1) - (BAND_SEV[a.meta.expected_band] ?? -1));
  }

  const table = el("table", "dock-table");
  const thead = el("thead");
  const bandTh = el("th", "sortable", "expected");
  bandTh.addEventListener("click", () => { expectSort.key = expectSort.key === "band" ? "default" : "band"; renderExpectation(root); });
  const hr = el("tr");
  hr.appendChild(el("th", "", "preset"));
  hr.appendChild(el("th", "", "intensity"));
  hr.appendChild(bandTh);
  hr.appendChild(el("th", "", "measured geometry → target window"));
  hr.appendChild(el("th", "", "verdict"));
  thead.appendChild(hr);
  table.appendChild(thead);

  const tbody = el("tbody");
  let inBand = 0, judged = 0;
  for (const { cell, meta } of rows) {
    const comp = geometryComposite(cell);
    const v = verdictFor(cell);
    if (comp.value !== null && meta.expected_band && COMPOSITE_BANDS[meta.expected_band]) { judged += 1; if (v.cls === "in") inBand += 1; }
    const tr = el("tr", "row");
    tr.dataset.key = cellKey(cell);
    tr.addEventListener("click", () => selectByCell(cell));

    const pc = el("td");
    pc.appendChild(el("div", "preset-cell",
      `<span class="cat-dot ${esc(meta.category || "")}"></span><span class="nm">${esc(cell.preset_name)}</span>`));
    tr.appendChild(pc);
    tr.appendChild(el("td", "", `<span class="intensity-chip">${esc(meta.intensity || "-")}</span>`));
    tr.appendChild(el("td", "", `<span class="band-pip" data-band="${esc(meta.expected_band || "")}">${esc(meta.expected_band || "-")}</span>`));

    const stripTd = el("td");
    stripTd.appendChild(measuredStrip(comp.value, meta.expected_band));
    bindTip(stripTd, () => expectTip(cell, comp));
    tr.appendChild(stripTd);

    tr.appendChild(el("td", "", `<span class="verdict ${v.cls}">${v.label}</span>`));
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  root.appendChild(table);
  root.appendChild(el("div", "expect-foot", `in-band ${inBand} / ${judged} cells · band = target window on the 0..1 geometry composite`));
  markSelectedRow(root);
}

function measuredStrip(comp, band) {
  const W = 230, H = 16, pad = 1;
  const s = svg("svg", { class: "strip-svg", width: W, height: H });
  s.appendChild(svg("rect", { x: pad, y: 3, width: W - 2 * pad, height: H - 6, rx: 2, fill: "#1c1f26" }));
  const win = COMPOSITE_BANDS[band];
  const sx = (t) => pad + clamp01(t) * (W - 2 * pad);
  if (win) {
    const cvar = { none: "var(--band-none)", small: "var(--band-small)", moderate: "var(--band-moderate)", large: "var(--band-large)" }[band] || "var(--fg-3)";
    const r = svg("rect", { x: sx(win[0]), y: 2, width: sx(win[1]) - sx(win[0]), height: H - 4, rx: 2 });
    r.setAttribute("style", `fill:${cvar};opacity:0.22`);
    s.appendChild(r);
    s.appendChild(svg("line", { x1: sx(win[0]), y1: 1, x2: sx(win[0]), y2: H - 1, stroke: "#4a4f5b", "stroke-width": 1 }));
    s.appendChild(svg("line", { x1: sx(win[1]), y1: 1, x2: sx(win[1]), y2: H - 1, stroke: "#4a4f5b", "stroke-width": 1 }));
  }
  if (comp === null) {
    s.appendChild(svg("rect", { x: pad, y: 3, width: W - 2 * pad, height: H - 6, rx: 2, fill: "url(#dock-hatch)" }));
  } else {
    s.appendChild(svg("rect", { x: pad, y: 4, width: Math.max(2, sx(comp) - pad), height: H - 8, rx: 2, fill: badnessColor(comp) }));
    s.appendChild(svg("line", { x1: sx(comp), y1: 1, x2: sx(comp), y2: H - 1, stroke: "#e7e9ee", "stroke-width": 1 }));
  }
  return s;
}

function expectTip(cell, comp) {
  const geo = geometryMetrics();
  let lines = "";
  for (const m of geo) {
    const v = rawValue(cell, m);
    const info = metricInfo(m);
    const hasLayer = !!firstLayerKey(cell, m);
    lines += `<span class="tt-k">${esc(info.label)}${hasLayer ? " ◧" : ""}</span> ${fmtValue(v, info.unit)}<br>`;
  }
  const head = comp.value === null ? "no geometry measured" : `geometry ${comp.value.toFixed(2)} (${comp.k}/${comp.total})`;
  return `<div class="tt-head">${esc(cell.preset_name)} · ${head}</div>${lines}`;
}

// ----- Matrix ---------------------------------------------------------------

function renderMatrix(root) {
  const scene = currentScene();
  const cols = metricColumns();
  const cells = okCells(scene);
  if (cells.length === 0) { root.innerHTML = `<div class="dock-empty">no generations in this scene</div>`; return; }

  const sig = `${scene.item_id}|${matrixSort.metric || ""}`;
  if (root._sig === sig) { markSelectedRow(root); return; }
  root._sig = sig;
  root.innerHTML = "";

  const info = state.manifest.metric_info || {};
  const ranges = sceneRanges(scene, cols);
  const firstAppearance = cols.find((m) => info[m].group === "appearance");

  const table = el("table", "dock-table");
  // header
  const thead = el("thead");
  const hr = el("tr");
  hr.appendChild(el("th", "sticky-col", "preset"));
  hr.appendChild(el("th", "num", "g"));
  for (const m of cols) {
    const th = el("th", "num sortable" + (m === firstAppearance ? " mx-group-div" : "") + (m === "met3r_consistency" ? " mx-thesis" : ""), esc(info[m].short));
    th.title = `${info[m].label}: ${info[m].lower_better ? "lower" : "higher"} = more consistent${m === "met3r_consistency" ? " (thesis metric)" : ""}`;
    th.addEventListener("click", () => { matrixSort.metric = matrixSort.metric === m ? null : m; renderMatrix(root); });
    hr.appendChild(th);
  }
  thead.appendChild(hr);
  table.appendChild(thead);

  // body, grouped by category (or sorted by a metric column)
  const tbody = el("tbody");
  const catOrder = { calibration: 0, preserving: 1, changing: 2, "": 3 };
  let ordered;
  if (matrixSort.metric) {
    const m = matrixSort.metric;
    ordered = cells.slice().sort((a, b) => {
      const va = rawValue(a, m), vb = rawValue(b, m);
      if (va === null) return 1; if (vb === null) return -1;
      // direction-aware: most-changed first
      return info[m].lower_better ? vb - va : va - vb;
    }).map((c) => ({ cell: c, cat: null }));
  } else {
    ordered = cells.slice().sort((a, b) => {
      const ca = catOrder[(state.manifest.preset_meta[a.preset_name] || {}).category || ""] ?? 9;
      const cb = catOrder[(state.manifest.preset_meta[b.preset_name] || {}).category || ""] ?? 9;
      return ca - cb;
    }).map((c) => ({ cell: c, cat: (state.manifest.preset_meta[c.preset_name] || {}).category || "" }));
  }

  let lastCat = null;
  for (const { cell, cat } of ordered) {
    if (!matrixSort.metric && cat !== lastCat) {
      lastCat = cat;
      const gr = el("tr", "grp-row");
      gr.appendChild(el("td", "", cat || "other"));
      const filler = el("td"); filler.colSpan = cols.length + 1; gr.appendChild(filler);
      tbody.appendChild(gr);
    }
    const meta = state.manifest.preset_meta[cell.preset_name] || {};
    const tr = el("tr", "row");
    tr.dataset.key = cellKey(cell);
    tr.addEventListener("click", () => selectByCell(cell));

    const pc = el("td", "sticky-col");
    pc.appendChild(el("div", "preset-cell",
      `<span class="cat-dot ${esc(meta.category || "")}"></span><span class="nm">${esc(cell.preset_name)}</span>` +
      `<span class="band-pip" data-band="${esc(meta.expected_band || "")}">${esc((meta.expected_band || "-")[0])}</span>`));
    tr.appendChild(pc);

    const comp = geometryComposite(cell);
    const gtd = el("td", "mx-g");
    const sw = el("span", "mx-g-swatch");
    sw.style.background = comp.value === null ? "var(--bg-2)" : badnessColor(comp.value);
    sw.title = comp.value === null ? "no geometry metric" : `geometry composite ${comp.value.toFixed(2)} (${comp.k}/${comp.total})`;
    gtd.appendChild(sw);
    tr.appendChild(gtd);

    for (const m of cols) {
      const td = el("td", "mx-cell" + (m === firstAppearance ? " mx-group-div" : ""));
      const rec = cell.metrics && cell.metrics[m];
      const v = rawValue(cell, m);
      if (rec && rec.skipped) {
        td.classList.add("skip");
        td.textContent = "skip";
        td.title = `${cell.preset_name} · ${info[m].label}: skipped${rec.reason ? " (" + rec.reason + ")" : ""}`;
      } else if (v === null) {
        td.classList.add("nodata");
        td.innerHTML = `<span class="mx-val">-</span>`;
        td.title = `${cell.preset_name} · ${info[m].label}: not measured`;
      } else {
        const b = badness(v, ranges[m], info[m].lower_better);
        td.style.background = badnessColor(b);
        const pct = runPercentile(m, v);
        td.innerHTML = `<span class="mx-val">${esc(fmtValue(v, ""))}</span>` +
          (pct === null ? "" : `<span class="mx-tick"><i style="left:${(clamp01(pct) * 100).toFixed(0)}%"></i></span>`);
        const layerKey = firstLayerKey(cell, m);
        if (layerKey) td.classList.add("layer-able");
        td.title = `${cell.preset_name} · ${info[m].label}: ${fmtValue(v, info[m].unit)}` +
          (pct === null ? "" : ` · run p${Math.round(pct * 100)}`) + (layerKey ? " · click → layer" : "");
        td.addEventListener("click", (e) => { e.stopPropagation(); selectAndMaybeLayer(cell, m); });
      }
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);

  // scene-median footer
  const tfoot = el("tfoot");
  const fr = el("tr");
  fr.appendChild(el("td", "sticky-col", "scene median"));
  fr.appendChild(el("td", "", ""));
  for (const m of cols) {
    const vals = cells.map((c) => rawValue(c, m)).filter((x) => x !== null).sort((a, b) => a - b);
    const med = vals.length ? (vals.length % 2 ? vals[(vals.length - 1) / 2] : (vals[vals.length / 2 - 1] + vals[vals.length / 2]) / 2) : null;
    fr.appendChild(el("td", "", esc(fmtValue(med, ""))));
  }
  tfoot.appendChild(fr);
  table.appendChild(tfoot);

  root.appendChild(table);
  markSelectedRow(root);
}

// ----- Inspect --------------------------------------------------------------

function renderInspect(root) {
  const cell = currentCell();
  if (!cell || cell.status !== "ok") { root.innerHTML = `<div class="dock-empty">select a generation to inspect</div>`; return; }
  root.innerHTML = "";
  const info = state.manifest.metric_info || {};
  const scene = currentScene();
  const ranges = sceneRanges(scene, metricColumns());

  const table = el("table", "dock-table");
  const tbody = el("tbody");
  const groups = [["geometry", geometryMetrics()], ["appearance", appearanceMetrics()]];
  for (const [gname, metrics] of groups) {
    if (metrics.length === 0) continue;
    // met3r pinned to top of geometry
    const ordered = gname === "geometry"
      ? ["met3r_consistency", ...metrics.filter((m) => m !== "met3r_consistency")].filter((m) => metrics.includes(m))
      : metrics;
    const gr = el("tr", "grp-row"); const gtd = el("td"); gtd.colSpan = 3; gtd.textContent = gname; gr.appendChild(gtd); tbody.appendChild(gr);
    for (const m of ordered) {
      const tr = el("tr", "tape-row" + (m === "met3r_consistency" ? " thesis" : ""));
      const rec = cell.metrics && cell.metrics[m];
      const v = rawValue(cell, m);
      const layerKey = firstLayerKey(cell, m);
      const labelTd = el("td");
      labelTd.innerHTML = `<span class="tape-label">${esc(info[m].label)}${m === "met3r_consistency" ? " (thesis)" : ""}</span>`;
      if (layerKey) {
        const lk = el("span", "layer-link", "◧ layer");
        lk.addEventListener("click", () => selectAndMaybeLayer(cell, m));
        labelTd.appendChild(lk);
      }
      tr.appendChild(labelTd);

      const valTd = el("td", "num");
      valTd.textContent = (rec && rec.skipped) ? "skipped" : fmtValue(v, info[m].unit);
      if (rec && rec.skipped) { valTd.classList.add("tape-skip"); valTd.title = rec.reason || "skipped"; }
      tr.appendChild(valTd);

      const gTd = el("td");
      gTd.appendChild(tapeGauge(m, v, ranges[m], info[m]));
      tr.appendChild(gTd);
      tbody.appendChild(tr);
    }
  }
  table.appendChild(tbody);
  root.appendChild(table);

  root.appendChild(diffStrip(cell, root));

  // Scroll the pinned MEt3R row back into view on a NEW cell, but not on the
  // in-place diff reload (same cell) which would yank the diff strip off-screen.
  if (cell.pair_id !== lastInspectPid) { root.scrollTop = 0; lastInspectPid = cell.pair_id; }
}

// Dual-track gauge in [0,1]: badness-ramp track, run-median notch, a solid bar
// = within-scene badness, a hollow circle = run-wide percentile (both 0..1).
function tapeGauge(metric, v, range, info) {
  const W = 150, H = 12;
  const s = svg("svg", { class: "strip-svg", width: W, height: H });
  const st = ensureRunStats()[metric];
  if (v === null || !st || st.n === 0) {
    s.appendChild(svg("rect", { x: 0, y: 4, width: W, height: 4, rx: 2, fill: "#1c1f26" }));
    addText(s, W / 2, H - 2, st && st.n ? "not measured here" : "no run data", { "text-anchor": "middle", "font-size": 8 });
    return s;
  }
  // ramp track
  s.appendChild(svg("rect", { x: 0, y: 4, width: W, height: 4, rx: 2, fill: "url(#dock-ramp)" }));
  // run-median notch (50th pct)
  s.appendChild(svg("line", { x1: W * 0.5, y1: 1, x2: W * 0.5, y2: H - 1, stroke: "#0c0d10", "stroke-width": 1, opacity: 0.5 }));
  const sb = badness(v, range, info.lower_better);
  if (sb !== null) s.appendChild(svg("rect", { x: 0, y: 4, width: Math.max(1, clamp01(sb) * W), height: 4, rx: 2, fill: badnessColor(sb), opacity: 0.85 }));
  const pct = runPercentile(metric, v);
  if (pct !== null) {
    const cx = clamp01(pct) * W;
    s.appendChild(svg("circle", { cx, cy: 6, r: 3.4, fill: "none", stroke: "#e7e9ee", "stroke-width": 1.4 }));
  }
  bindTip(s, () => {
    const sceneRank = sb === null ? "-" : `${Math.round(clamp01(sb) * 100)}%`;
    const runP = pct === null ? "-" : `p${Math.round(clamp01(pct) * 100)}`;
    return `<div class="tt-head">${esc(info.label)}</div>` +
      `<span class="tt-k">within-scene</span> ${sceneRank} (bar) · <span class="tt-k">run</span> ${runP} (○)<br>` +
      `<span class="tt-k">run range</span> ${fmtValue(st.min, "")}..${fmtValue(st.max, "")}`;
  });
  return s;
}

// Sanity thresholds on diff mean (0..255), matching sidebar.renderSanityChip.
const DIFF_BANDS = { none: [0, 4], small: [1, 12], moderate: [6, 40], large: [20, 255] };

function diffStrip(cell, root) {
  const box = el("div", "inspect-diff");
  box.appendChild(el("h4", "", "diff  |output − input|  (0..255)"));
  if (cell.diff_available === false) {
    box.appendChild(el("div", "diff-cap", "diff unavailable: source images not in this run"));
    return box;
  }
  const stats = state.diff.stats.get(cell.pair_id);
  if (!stats) {
    const btn = el("button", "ghost", "load diff distribution");
    btn.addEventListener("click", async () => {
      btn.textContent = "computing…"; btn.disabled = true;
      try { await fetchDiffStats(cell.pair_id); if (currentCell() === cell) renderInspect(root); }
      catch { btn.textContent = "diff failed"; }
    });
    box.appendChild(btn);
    return box;
  }
  const band = (state.manifest.preset_meta[cell.preset_name] || {}).expected_band || "";
  box.appendChild(diffStripSvg(stats, band));
  const note = sanityNote(stats.mean, band);
  const cap = el("div", "diff-cap",
    `sanity: ${note} (μ=${stats.mean.toFixed(1)}) · <span class="clk">open Diff mode →</span>`);
  cap.querySelector(".clk").addEventListener("click", () => setMode("diff"));
  box.appendChild(cap);
  return box;
}

function diffStripSvg(stats, band) {
  const W = Math.min(560, 360), H = 34, pad = 6;
  const s = svg("svg", { class: "diff-strip-svg", width: "100%", height: H, viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none" });
  const x = (v) => pad + clamp01(v / 255) * (W - 2 * pad);
  s.appendChild(svg("line", { x1: pad, y1: 20, x2: W - pad, y2: 20, stroke: "#2a2e38", "stroke-width": 1 }));
  const win = DIFF_BANDS[band];
  if (win) {
    const cvar = { none: "var(--band-none)", small: "var(--band-small)", moderate: "var(--band-moderate)", large: "var(--band-large)" }[band] || "var(--fg-3)";
    const r = svg("rect", { x: x(win[0]), y: 8, width: x(win[1]) - x(win[0]), height: 16, rx: 2 });
    r.setAttribute("style", `fill:${cvar};opacity:0.18`);
    s.appendChild(r);
  }
  for (const [k, col] of [["p50", "#7d8290"], ["p95", "#b6bac5"], ["p99", "#b6bac5"], ["max", "#4a4f5b"]]) {
    if (typeof stats[k] !== "number") continue;
    const ln = svg("line", { x1: x(stats[k]), y1: 10, x2: x(stats[k]), y2: 22, stroke: col, "stroke-width": k === "p95" ? 2 : 1 });
    const ttl = svg("title"); ttl.textContent = `${k} = ${stats[k].toFixed(0)}`; ln.appendChild(ttl);
    s.appendChild(ln);
    // label only p95 + max textually; p50/p99 cluster near the left for
    // low-diff cells and overlap, so they carry a hover title instead.
    if (k === "p95" || k === "max") addText(s, x(stats[k]), 32, k, { "text-anchor": "middle", "font-size": 8 });
  }
  // mean caret, coloured by band note
  const note = sanityNote(stats.mean, band);
  const mc = note === "above band" ? "#d96363" : note === "in band" ? "#6fbf73" : "#7d8290";
  const mx = x(stats.mean);
  const car = svg("path", { d: `M${mx - 4} 4 L${mx + 4} 4 L${mx} 10 Z`, fill: mc });
  s.appendChild(car);
  addText(s, pad, 32, "0", { "font-size": 8 });
  addText(s, W - pad, 32, "255", { "text-anchor": "end", "font-size": 8 });
  return s;
}

function sanityNote(mean, band) {
  const win = DIFF_BANDS[band];
  if (!win) return "no expectation";
  if (mean < win[0]) return "below band";
  if (mean > win[1]) return "above band";
  return "in band";
}

async function fetchDiffStats(pid) {
  if (state.diff.stats.has(pid)) return state.diff.stats.get(pid);
  const resp = await fetch(`/api/diff/${pid}.json`);
  if (!resp.ok) throw new Error(`diff ${resp.status}`);
  const s = await resp.json();
  state.diff.stats.set(pid, s);
  return s;
}

// ----- selection highlight (light path) -------------------------------------

function markSelectedRow(root) {
  const cur = currentCell();
  const key = cur ? cellKey(cur) : null;
  let active = null;
  for (const tr of root.querySelectorAll("tr.row")) {
    const on = tr.dataset.key === key;
    tr.classList.toggle("sel", on);
    if (on) active = tr;
  }
  if (active) active.scrollIntoView({ block: "nearest" });
}
