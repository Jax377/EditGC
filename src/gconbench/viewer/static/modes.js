// Mode-specific rendering. All modes read from the same `state.viewport` so
// pan/zoom is shared.

import { state, currentScene, currentCell, selectPreset, cellKey } from "/static/viewer.js";
import { requestRender, imageDims } from "/static/viewport.js";
import { renderMetadata } from "/static/sidebar.js";
import { activeLayer, activeLayerKind, diagBitmaps, overlayFor, cellHasLayer, layerLabel, layerHalfLabels } from "/static/layers.js";

let mode = "compare";

// Whether the user has chosen a mode manually this session. Once true, the
// scene-type default (applyDefaultModeForScene) stops overriding their pick:
// session-sticky, not persisted (no localStorage), per the design decision.
let userPickedMode = false;

export function currentMode() { return mode; }

// Mark that a mode change came from the user (a tab click or a 1-5 key), not
// from the scene-type defaulting. Call this from the user-facing handlers only.
export function markUserPickedMode() { userPickedMode = true; }

// Default viewport mode per scene type. gt_validation/edit/mixed browse with
// Compare; variant scenes open on the capture strip.
const DEFAULT_MODE_BY_TYPE = {
  gt_validation: "compare",
  variant: "capturestrip",
  edit: "compare",
  mixed: "compare",
};

// Apply the scene-type default mode on a scene switch, unless the user has
// already picked a mode this session (then their choice wins). Called from
// selectScene, so the first-load scene also honors its type.
export function applyDefaultModeForScene(scene) {
  if (userPickedMode || !scene) return;
  setMode(DEFAULT_MODE_BY_TYPE[scene.scene_type] || "compare");
}

export function setMode(next) {
  if (mode === next) return;
  mode = next;
  for (const btn of document.querySelectorAll("#mode-tabs button")) {
    btn.classList.toggle("active", btn.dataset.mode === next);
  }
  document.getElementById("slider-line").hidden = next !== "slider";
  document.getElementById("grid-overlay").hidden = next !== "grid";
  document.getElementById("strip-overlay").hidden = next !== "capturestrip";
  document.getElementById("diff-overlay").hidden = next !== "diff";
  // Layers only affect compare/slider; hide the bar where toggling does nothing.
  const layerBar = document.getElementById("layer-bar");
  const hasLayers = (document.getElementById("layer-tabs")?.children.length || 0) > 0;
  layerBar.hidden = !hasLayers || next === "grid" || next === "diff" || next === "capturestrip";
  if (next === "slider") setupSliderDrag();
  if (next === "diff") loadDiffImage();
  requestRender();
  renderMetadata();
}

// Reflect per-cell availability in the top tabs: dim Diff when the current
// cell's source images were not materialised in this run (diff is computed
// from them on demand, so it cannot exist without them).
export function refreshModeAvailability() {
  const cell = currentCell();
  const diffBtn = document.querySelector('#mode-tabs button[data-mode="diff"]');
  if (diffBtn) {
    diffBtn.classList.toggle(
      "no-data", !!cell && cell.status === "ok" && cell.diff_available === false,
    );
  }
}

export function renderMode(ctx) {
  switch (mode) {
    case "compare": drawCompare(ctx); break;
    case "slider": drawSlider(ctx); break;
    case "grid": drawGrid(ctx); break;
    case "diff": drawDiff(ctx); break;
    case "capturestrip": drawCaptureStrip(ctx); break;
  }
  drawLoupe(ctx);
  updateTag(ctx);
}

// ---- helpers ---------------------------------------------------------------

function bestBitmap(slot) {
  if (!slot) return null;
  return slot.full || slot.preview || null;
}

// Resolve the (input, output) bitmaps to draw for the active layer. For the
// "rgb" layer this is the original images; for a diagnostic layer it's the
// precomputed metric maps (or null while loading / if not precomputed).
function sources(bitmaps, cell) {
  // Overlay layers draw vectors on top of the original images, so they use the
  // RGB bitmaps too.
  if (activeLayer() === "rgb" || activeLayerKind() === "overlay") {
    return {
      // An aligned cell draws only its input_crop of the input (null until cut).
      inputBm: cell?.input_crop
        ? bitmaps.inputCrops.get(cellKey(cell)) || null
        : bestBitmap(bitmaps.input),
      outBm: cell ? bestBitmap(bitmaps.cells.get(cellKey(cell))) : null,
    };
  }
  const d = diagBitmaps(cell);
  return { inputBm: d?.input || null, outBm: d?.output || null };
}

// Draw an image-space vector overlay (lines/arrows) clipped to ``clipRect``,
// using the same transform as the underlying image draw so it tracks pan/zoom.
// ``xOffset`` shifts the image origin (compare mode draws the output half at
// x = half; slider mode draws both images at x = 0 and clips instead).
// ``payload`` coords are in native pixels (payload.width/height).
function drawOverlayClipped(c, payload, viewport, dims, clipRect, xOffset = 0) {
  if (!payload) return;
  const ctx = c.getContext("2d");
  ctx.save();
  ctx.beginPath();
  ctx.rect(clipRect.x, clipRect.y, clipRect.w, clipRect.h);
  ctx.clip();
  ctx.translate(xOffset + viewport.x, viewport.y);
  ctx.scale(viewport.zoom, viewport.zoom);
  const sx = dims.w / (payload.width || dims.w);
  const sy = dims.h / (payload.height || dims.h);
  ctx.lineWidth = Math.max(0.5, 2 / viewport.zoom);
  ctx.strokeStyle = "#ffd166";
  ctx.fillStyle = "#ffd166";
  for (const ln of payload.lines || []) {
    ctx.beginPath();
    ctx.moveTo(ln[0] * sx, ln[1] * sy);
    ctx.lineTo(ln[2] * sx, ln[3] * sy);
    ctx.stroke();
  }
  const head = Math.max(2, 6 / viewport.zoom);
  for (const a of payload.arrows || []) {
    const x = a[0] * sx, y = a[1] * sy;
    const ex = x + a[2] * sx, ey = y + a[3] * sy;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(ex, ey);
    ctx.stroke();
    const ang = Math.atan2(ey - y, ex - x);
    ctx.beginPath();
    ctx.moveTo(ex, ey);
    ctx.lineTo(ex - head * Math.cos(ang - 0.4), ey - head * Math.sin(ang - 0.4));
    ctx.lineTo(ex - head * Math.cos(ang + 0.4), ey - head * Math.sin(ang + 0.4));
    ctx.closePath();
    ctx.fill();
  }
  ctx.restore();
}

function drawImageToCanvas(c, bm, viewport, dims, clipRect) {
  const ctx = c.getContext("2d");
  ctx.save();
  ctx.clearRect(0, 0, c.width, c.height);
  if (clipRect) {
    ctx.beginPath();
    ctx.rect(clipRect.x, clipRect.y, clipRect.w, clipRect.h);
    ctx.clip();
  }
  ctx.translate(viewport.x, viewport.y);
  ctx.scale(viewport.zoom, viewport.zoom);
  ctx.imageSmoothingEnabled = false;
  if (bm) {
    // Draw into image-coord space at native size. The bitmap may itself be a
    // preview (smaller than dims), scale it up to match.
    ctx.drawImage(bm, 0, 0, bm.width, bm.height, 0, 0, dims.w, dims.h);
  } else {
    // Placeholder shimmer.
    ctx.fillStyle = "#1c1f26";
    ctx.fillRect(0, 0, dims.w, dims.h);
  }
  ctx.restore();
}

function clearCanvas(c) {
  const ctx = c.getContext("2d");
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, c.width, c.height);
  ctx.restore();
}

// Honest empty state: a diagnostic layer is selected but this particular cell
// has no precomputed artifacts for it. Shows a message instead of a silent
// placeholder, so "no data here" never reads as "the viewer is broken".
function drawLayerUnavailable(canvasA, canvasB, label) {
  clearCanvas(canvasA);   // leaves the DPR transform active -> draw in CSS px
  clearCanvas(canvasB);
  const c = canvasA;
  const ctx = c.getContext("2d");
  const w = c.style.width ? parseFloat(c.style.width) : c.width;
  const h = c.style.height ? parseFloat(c.style.height) : c.height;
  ctx.save();
  ctx.textAlign = "center";
  ctx.fillStyle = "#8b90a0";
  ctx.font = "14px ui-monospace, monospace";
  ctx.fillText(`${label}: not precomputed for this cell`, w / 2, h / 2 - 8);
  ctx.fillStyle = "#5b6072";
  ctx.font = "11px ui-monospace, monospace";
  ctx.fillText("run gconbench-diagnostics to add this layer", w / 2, h / 2 + 12);
  ctx.restore();
}

// ---- compare ---------------------------------------------------------------

function drawCompare({ canvasA, canvasB, viewport, bitmaps, cell, scene }) {
  // Side-by-side: source left half, output right half. Both share
  // image-coordinate viewport, so zoom + pan move them together.
  const w = canvasA.style.width ? parseFloat(canvasA.style.width) : canvasA.width;
  const half = w / 2;
  const h = canvasA.style.height ? parseFloat(canvasA.style.height) : canvasA.height;
  const dims = imageDims() || { w: 1, h: 1 };

  const layer = activeLayer();
  if (layer !== "rgb" && !cellHasLayer(cell, layer)) {
    drawLayerUnavailable(canvasA, canvasB, layerLabel(layer));
    return;
  }

  const { inputBm, outBm } = sources(bitmaps, cell);

  clearCanvas(canvasB);
  const ctx = canvasA.getContext("2d");
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvasA.width, canvasA.height);
  ctx.restore();

  // Left: input. Right: output. Same viewport. A diagnostic layer can name its
  // halves (e.g. "GT" / "pred"); RGB falls back to "input" / the preset name.
  const hl = layerHalfLabels(activeLayer());
  drawHalf(canvasA, inputBm, viewport, dims, 0, half, h, hl?.input ?? "input");
  drawHalf(canvasA, outBm, viewport, dims, half, half, h, hl?.output ?? (cell?.preset_name || ""));

  // Vector overlays (perspective up-field, geocalib horizon, ...) on top.
  if (activeLayerKind() === "overlay") {
    const ov = overlayFor(cell);
    if (ov) {
      drawOverlayClipped(canvasA, ov.input, viewport, dims, { x: 0, y: 0, w: half, h }, 0);
      drawOverlayClipped(canvasA, ov.output, viewport, dims, { x: half, y: 0, w: half, h }, half);
    }
  }
  drawDivider(canvasA, half, h);
}

function drawHalf(c, bm, viewport, dims, xOffset, width, height, label) {
  const ctx = c.getContext("2d");
  ctx.save();
  ctx.beginPath();
  ctx.rect(xOffset, 0, width, height);
  ctx.clip();
  ctx.translate(xOffset + viewport.x, viewport.y);
  ctx.scale(viewport.zoom, viewport.zoom);
  ctx.imageSmoothingEnabled = false;
  if (bm) {
    ctx.drawImage(bm, 0, 0, bm.width, bm.height, 0, 0, dims.w, dims.h);
  } else {
    ctx.fillStyle = "#1c1f26";
    ctx.fillRect(0, 0, dims.w, dims.h);
  }
  ctx.restore();
  // Side label.
  ctx.save();
  ctx.fillStyle = "rgba(12,13,16,0.75)";
  ctx.strokeStyle = "#2a2e38";
  ctx.font = "11px ui-monospace, monospace";
  const text = label;
  const tw = ctx.measureText(text).width + 12;
  ctx.fillRect(xOffset + 8, 8, tw, 18);
  ctx.strokeRect(xOffset + 8, 8, tw, 18);
  ctx.fillStyle = "#e7e9ee";
  ctx.fillText(text, xOffset + 14, 21);
  ctx.restore();
}

function drawDivider(c, x, h) {
  const ctx = c.getContext("2d");
  ctx.save();
  ctx.strokeStyle = "#2a2e38";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(x, 0);
  ctx.lineTo(x, h);
  ctx.stroke();
  ctx.restore();
}

// ---- slider ----------------------------------------------------------------

function drawSlider({ canvasA, canvasB, viewport, bitmaps, cell, sliderPct, host }) {
  const dims = imageDims() || { w: 1, h: 1 };

  const layer = activeLayer();
  if (layer !== "rgb" && !cellHasLayer(cell, layer)) {
    drawLayerUnavailable(canvasA, canvasB, layerLabel(layer));
    return;
  }

  const { inputBm, outBm } = sources(bitmaps, cell);

  // canvasA: input (below). canvasB: output (clipped above).
  const rect = host.getBoundingClientRect();
  const sliderX = rect.width * sliderPct;
  drawImageToCanvas(canvasA, inputBm, viewport, dims, null);
  drawImageToCanvas(canvasB, outBm, viewport, dims, {
    x: 0, y: 0, w: sliderX, h: rect.height,
  });

  // Vector overlays, with the slider's clipping semantics: output vectors only
  // left of the slider line (matching canvasB's image clip), input vectors only
  // right of it (where the input image is the visible one).
  if (activeLayerKind() === "overlay") {
    const ov = overlayFor(cell);
    if (ov) {
      drawOverlayClipped(canvasA, ov.input, viewport, dims, {
        x: sliderX, y: 0, w: rect.width - sliderX, h: rect.height,
      });
      drawOverlayClipped(canvasB, ov.output, viewport, dims, {
        x: 0, y: 0, w: sliderX, h: rect.height,
      });
    }
  }

  // Move the DOM slider line.
  const line = document.getElementById("slider-line");
  line.style.left = `${sliderX}px`;
}

function setupSliderDrag() {
  const line = document.getElementById("slider-line");
  const host = document.getElementById("viewport-host");
  if (line._wired) return;
  line._wired = true;
  let dragging = false;
  const onDown = (e) => {
    dragging = true;
    line.setPointerCapture(e.pointerId);
    e.stopPropagation();
  };
  const onMove = (e) => {
    if (!dragging) return;
    const rect = host.getBoundingClientRect();
    const pct = (e.clientX - rect.left) / rect.width;
    state.sliderPct = Math.max(0, Math.min(1, pct));
    requestRender();
    e.stopPropagation();
  };
  const onUp = (e) => {
    dragging = false;
    try { line.releasePointerCapture(e.pointerId); } catch (_) {}
  };
  line.addEventListener("pointerdown", onDown);
  window.addEventListener("pointermove", onMove);
  window.addEventListener("pointerup", onUp);
}

// ---- grid ------------------------------------------------------------------

function drawGrid({ canvasA, canvasB, scene, bitmaps }) {
  // The canvases get cleared; the actual grid is a separate DOM overlay.
  clearCanvas(canvasA);
  clearCanvas(canvasB);
  buildGridDOM(scene, bitmaps);
}

function buildGridDOM(scene, bitmaps) {
  const root = document.getElementById("grid-overlay");
  if (root._sceneId === scene.item_id) {
    // Update preset highlight + load states only.
    const cur = currentCell();
    const activeKey = cur ? cellKey(cur) : "";
    for (const el of root.querySelectorAll(".grid-tile")) {
      el.classList.toggle("pinned", el.dataset.key === activeKey);
      const slot = bitmaps.cells.get(el.dataset.key);
      const img = el.querySelector("img");
      if (img && slot && (slot.full || slot.preview) && !img.src) {
        img.src = previewUrl(slot.sha);
      }
    }
    return;
  }
  root._sceneId = scene.item_id;
  root.innerHTML = "";

  // Pinned source tile.
  const sourceTile = document.createElement("div");
  sourceTile.className = "grid-tile pinned";
  sourceTile.dataset.key = "__input__";
  sourceTile.innerHTML = `
    <div class="tile-img"><img alt="source" src="${previewUrl(scene.input.sha256)}" /></div>
    <div class="tile-meta">
      <span class="cat-dot calibration"></span>
      <span class="preset-name">source</span>
    </div>
  `;
  root.appendChild(sourceTile);

  for (const cell of scene.cells) {
    const tile = document.createElement("div");
    const ok = cell.status === "ok";
    tile.className = "grid-tile" + (ok ? "" : " failed");
    tile.dataset.key = cellKey(cell);
    const meta = (state.manifest.preset_meta || {})[cell.preset_name] || {};
    const sha = ok ? cell.output.sha256 : "";
    tile.innerHTML = `
      <div class="tile-img">
        ${ok ? `<img alt="${escapeHtml(cell.preset_name)}" src="${previewUrl(sha)}" />`
              : `<div class="err-msg">⚠ ${escapeHtml(cell.error || "failed")}</div>`}
      </div>
      <div class="tile-meta">
        <span class="cat-dot ${meta.category || ""}"></span>
        <span class="preset-name">${escapeHtml(cell.preset_name)}</span>
      </div>
    `;
    tile.addEventListener("click", () => {
      if (cell.status !== "ok") return;
      const idx = state.filteredCells.indexOf(cell);
      if (idx >= 0) {
        selectPreset(idx);
        setMode("slider");
      }
    });
    root.appendChild(tile);
  }
}

// ---- capture strip ---------------------------------------------------------
// A horizontal thumbnail row for variant scenes: the fixed capture (scene input)
// followed by each real appearance variant, set apart from any edits. The canvas
// is cleared; the strip itself is a DOM overlay (scrollable, per-tile badges),
// mirroring grid mode's canvas-clear + DOM-overlay split.

function isRealVariant(cell) {
  return cell.pair_kind === "real_real" || cell.role === "positive_control";
}

function drawCaptureStrip({ canvasA, canvasB, scene, bitmaps }) {
  clearCanvas(canvasA);
  clearCanvas(canvasB);
  buildStripDOM(scene, bitmaps);
}

function buildStripDOM(scene, bitmaps) {
  const root = document.getElementById("strip-overlay");
  if (root._sceneId === scene.item_id) {
    // Same scene: only refresh the pinned highlight + lazy image sources.
    const cur = currentCell();
    const activeKey = cur ? cellKey(cur) : "";
    for (const el of root.querySelectorAll(".strip-tile")) {
      el.classList.toggle("pinned", el.dataset.key === activeKey);
      const slot = bitmaps.cells.get(el.dataset.key);
      const img = el.querySelector("img");
      if (img && slot && (slot.full || slot.preview) && !img.src) {
        img.src = previewUrl(slot.sha);
      }
    }
    return;
  }
  root._sceneId = scene.item_id;
  root.innerHTML = "";

  // The fixed capture (scene input) anchors the row.
  const capture = document.createElement("div");
  capture.className = "strip-tile capture pinned";
  capture.dataset.key = "__input__";
  capture.innerHTML = `
    <div class="tile-img"><img alt="capture" src="${previewUrl(scene.input.sha256)}" /></div>
    <div class="tile-meta"><span class="strip-badge cap">capture</span></div>
  `;
  root.appendChild(capture);

  for (const cell of scene.cells) {
    const ok = cell.status === "ok";
    const real = isRealVariant(cell);
    const tile = document.createElement("div");
    tile.className = "strip-tile " + (real ? "variant" : "edit") + (ok ? "" : " failed");
    tile.dataset.key = cellKey(cell);
    const sha = ok ? cell.output.sha256 : "";
    tile.innerHTML = `
      <div class="tile-img">
        ${ok ? `<img alt="${escapeHtml(cell.preset_name)}" src="${previewUrl(sha)}" />`
              : `<div class="err-msg">⚠ ${escapeHtml(cell.error || "failed")}</div>`}
      </div>
      <div class="tile-meta">
        <span class="strip-badge ${real ? "variant" : "edit"}">${real ? "real" : "edit"}</span>
        <span class="preset-name" title="${escapeHtml(cell.preset_name)}">${escapeHtml(cell.preset_name)}</span>
      </div>
    `;
    tile.addEventListener("click", () => {
      if (cell.status !== "ok") return;
      const idx = state.filteredCells.indexOf(cell);
      if (idx >= 0) selectPreset(idx); // pin it; stay in the strip (1/2 to compare)
    });
    root.appendChild(tile);
  }
}

function previewUrl(sha) { return sha ? `/preview/${sha}.jpg` : ""; }

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

// ---- diff ------------------------------------------------------------------

function drawDiff({ canvasA, canvasB, cell }) {
  clearCanvas(canvasA);
  clearCanvas(canvasB);
  const img = document.getElementById("diff-img");
  const stats = document.getElementById("diff-stats");
  if (!cell || cell.status !== "ok") {
    img.removeAttribute("src");
    stats.textContent = "diff unavailable for this cell";
    lastDiffPair = null; // else revisiting the prior pair keeps the blank view
    return;
  }
  // setMode("diff") early-returns on no-op, so navigation while already in
  // diff mode would otherwise leave the stale src in place. Re-trigger on
  // every render, loadDiffImage is idempotent (guarded by lastDiffPair).
  loadDiffImage();
}

let lastDiffPair = null;

function _currentClipValue() {
  const el = document.getElementById("diff-clip");
  return el ? el.value : "99";
}

function _diffUrl(pairId, clipValue) {
  return `/api/diff/${pairId}.png?clip=${clipValue}`;
}

async function loadDiffImage() {
  const cell = currentCell();
  const img = document.getElementById("diff-img");
  const stats = document.getElementById("diff-stats");
  if (!cell || cell.status !== "ok") {
    img.removeAttribute("src");
    stats.textContent = "diff unavailable for this cell";
    lastDiffPair = null;
    return;
  }
  // Claim the pair up front for EVERY outcome (success, failure, or no source
  // images), so drawDiff's per-render re-trigger is a no-op until the pair
  // changes. Previously a failure reset this to null, so every subsequent
  // render re-requested a known-bad pair -> the 404 storm in the event log.
  // Navigating to another pair and back still retries (lastDiffPair changes).
  if (lastDiffPair === cell.pair_id) return;
  const pid = cell.pair_id;
  lastDiffPair = pid;

  // Diff is computed on demand from the source images; if they were not
  // materialised in this run, say so instead of firing a request that 404s.
  if (cell.diff_available === false) {
    img.removeAttribute("src");
    stats.textContent = "diff unavailable: source images not in this run";
    return;
  }

  stats.textContent = "computing diff...";
  img.src = _diffUrl(pid, _currentClipValue());
  try {
    const resp = await fetch(`/api/diff/${pid}.json`);
    if (!resp.ok) {
      if (lastDiffPair === pid) {
        stats.textContent = `diff failed (${resp.status})`;
        img.removeAttribute("src"); // clear the broken-image icon
      }
      return;
    }
    const s = await resp.json();
    state.diff.stats.set(pid, s);
    if (lastDiffPair !== pid) return;
    stats.textContent =
      `mean=${s.mean.toFixed(1)}  p50=${s.p50.toFixed(0)}  ` +
      `p95=${s.p95.toFixed(0)}  p99=${s.p99.toFixed(0)}  max=${s.max.toFixed(0)}`;
    renderMetadata();
  } catch (e) {
    console.warn("diff stats fetch failed", e);
    if (lastDiffPair === pid) {
      stats.textContent = "diff failed (network)";
      img.removeAttribute("src");
    }
  } finally {
    _wireClipControl();
  }
}

let _clipDebounce = null;

function _wireClipControl() {
  const clip = document.getElementById("diff-clip");
  if (!clip || clip._wired) return;
  clip._wired = true;
  const valEl = document.getElementById("diff-clip-val");
  clip.addEventListener("input", () => {
    valEl.textContent = clip.value;
    // Debounce: continuous drag would otherwise fire dozens of HTTP requests.
    // 80 ms keeps interactive feel while letting the OS render at 60 fps.
    if (_clipDebounce) clearTimeout(_clipDebounce);
    _clipDebounce = setTimeout(() => {
      const cell = currentCell();
      if (!cell || cell.status !== "ok" || cell.diff_available === false) return;
      const img = document.getElementById("diff-img");
      img.src = _diffUrl(cell.pair_id, clip.value);
    }, 80);
  });
}

// ---- loupe overlay ---------------------------------------------------------

function drawLoupe(ctxArgs) {
  const loupe = document.getElementById("loupe");
  if (!state.loupe.active || (mode !== "compare" && mode !== "slider")) {
    loupe.hidden = true;
    return;
  }
  loupe.hidden = false;
  const size = 220;
  loupe.style.left = `${state.loupe.x - size / 2}px`;
  loupe.style.top = `${state.loupe.y - size / 2}px`;
  loupe.style.width = `${size}px`;
  loupe.style.height = `${size}px`;

  let lcanvas = loupe.querySelector("canvas");
  if (!lcanvas) {
    lcanvas = document.createElement("canvas");
    lcanvas.width = size;
    lcanvas.height = size;
    loupe.appendChild(lcanvas);
    const line = document.createElement("div");
    line.className = "loupe-line";
    loupe.appendChild(line);
  }
  const lctx = lcanvas.getContext("2d");
  lctx.clearRect(0, 0, size, size);
  lctx.imageSmoothingEnabled = false;

  const host = document.getElementById("viewport-host");
  const rect = host.getBoundingClientRect();
  const cx = state.loupe.x - rect.left;
  const cy = state.loupe.y - rect.top;
  // Image coord under cursor.
  const v = state.viewport;
  const ix = (cx - v.x) / v.zoom;
  const iy = (cy - v.y) / v.zoom;
  const dims = imageDims() || { w: 1, h: 1 };
  const scale = 4; // loupe zoom over image native
  const srcW = size / scale;
  const srcH = size / scale;
  const sx = ix - srcW / 2;
  const sy = iy - srcH / 2;

  const cell = currentCell();
  const { inputBm, outBm } = sources(state.bitmaps, cell);

  // Map image-coord patch to bitmap-coord patch (bitmap may be a preview).
  const drawPatch = (bm, clipX, clipW) => {
    if (!bm) return;
    const bx = sx * (bm.width / dims.w);
    const by = sy * (bm.height / dims.h);
    const bw = srcW * (bm.width / dims.w);
    const bh = srcH * (bm.height / dims.h);
    lctx.save();
    lctx.beginPath();
    lctx.rect(clipX, 0, clipW, size);
    lctx.clip();
    lctx.drawImage(bm, bx, by, bw, bh, 0, 0, size, size);
    lctx.restore();
  };

  if (mode === "compare") {
    // The cursor is over one of the two halves. We don't know which until we
    // check x against half-width, but it's more useful to always show
    // source|output split regardless of which side the cursor is over.
    drawPatch(inputBm, 0, size / 2);
    drawPatch(outBm, size / 2, size / 2);
  } else {
    // slider mode
    drawPatch(inputBm, 0, size / 2);
    drawPatch(outBm, size / 2, size / 2);
  }
}

// ---- viewport tag (top-left status) ---------------------------------------

function updateTag({ cell, viewport }) {
  const el = document.getElementById("viewport-tag");
  if (!cell) { el.textContent = ""; return; }
  const dims = imageDims();
  const zoomPct = (viewport.zoom * 100).toFixed(0);
  const layer = activeLayer();
  const layerTag = layer === "rgb" ? ""
    : `  ·  ◧ ${layer.split("/").pop()}${cellHasLayer(cell, layer) ? "" : " (no data)"}`;
  el.textContent = `${cell.preset_name}  ·  ${dims.w}×${dims.h}  ·  ${zoomPct}%${layerTag}`;
}
