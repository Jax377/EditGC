// Canvas viewport with persistent zoom/pan across preset swaps.
//
// All rendering happens in image-coordinate space. The transform
// ``ctx.setTransform(zoom, 0, 0, zoom, x, y)`` maps image -> canvas pixels.
// Viewport state lives in viewer.js's ``state.viewport`` and is preserved
// across preset changes (the killer feature for geometric inspection).

import { state, onZoomInteraction, currentScene, currentCell } from "/static/viewer.js";
import { renderMode, currentMode } from "/static/modes.js";

const MIN_ZOOM = 0.05;
const MAX_ZOOM = 32.0;

let canvasA, canvasB;
let host;
let dirty = false;
let rafScheduled = false;

export function initViewport() {
  canvasA = document.getElementById("canvas-a");
  canvasB = document.getElementById("canvas-b");
  host = document.getElementById("viewport-host");

  resizeBackingStore();
  window.addEventListener("resize", () => {
    resizeBackingStore();
    if (!state.hasInteracted) recomputeFitViewport();
    requestRender();
  });

  // Pointer-based pan and zoom.
  let panning = false;
  let lastX = 0, lastY = 0;
  host.addEventListener("pointerdown", (e) => {
    // Slider line owns its own drag handler.
    if (e.target.closest("#slider-line")) return;
    if (e.target.closest(".diff-controls")) return;
    if (currentMode() === "grid" || currentMode() === "diff") return;
    panning = true;
    lastX = e.clientX;
    lastY = e.clientY;
    host.setPointerCapture(e.pointerId);
  });
  host.addEventListener("pointermove", (e) => {
    state.loupe.x = e.clientX;
    state.loupe.y = e.clientY;
    if (state.loupe.active) requestRender();
    if (!panning) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    state.viewport.x += dx;
    state.viewport.y += dy;
    onZoomInteraction();
    requestRender();
  });
  host.addEventListener("pointerup", (e) => {
    panning = false;
    host.releasePointerCapture(e.pointerId);
  });
  host.addEventListener("pointercancel", () => { panning = false; });

  host.addEventListener("wheel", (e) => {
    if (currentMode() === "grid" || currentMode() === "diff") return;
    e.preventDefault();
    const rect = host.getBoundingClientRect();
    const cx = e.clientX - rect.left;
    const cy = e.clientY - rect.top;
    // Trackpad: many tiny deltas. Mouse wheel: large deltas. Same formula.
    const scale = Math.exp(-e.deltaY * 0.0015);
    zoomAround(cx, cy, scale);
    onZoomInteraction();
    requestRender();
  }, { passive: false });
}

export function recomputeFitViewport() {
  const dims = referenceDims();
  if (!dims) return;
  const rect = host.getBoundingClientRect();
  const fit = Math.min(rect.width / dims.w, rect.height / dims.h);
  state.viewport.zoom = fit;
  state.viewport.x = (rect.width - dims.w * fit) / 2;
  state.viewport.y = (rect.height - dims.h * fit) / 2;
}

function zoomAround(cx, cy, scale) {
  const v = state.viewport;
  const newZoom = clamp(v.zoom * scale, MIN_ZOOM, MAX_ZOOM);
  const ratio = newZoom / v.zoom;
  v.x = cx - ratio * (cx - v.x);
  v.y = cy - ratio * (cy - v.y);
  v.zoom = newZoom;
}

function clamp(x, lo, hi) { return x < lo ? lo : x > hi ? hi : x; }

function referenceDims() {
  // The "reference" image is the output (full geometry-rich frame). Input
  // is upscaled to match in compare/slider modes so coordinate space is
  // consistent across modes.
  const cell = currentCell();
  if (cell?.output) return { w: cell.output.width, h: cell.output.height };
  const scene = currentScene();
  if (scene) return { w: scene.input.width || 1, h: scene.input.height || 1 };
  return null;
}

function resizeBackingStore() {
  if (!canvasA) return;
  const dpr = Math.max(1, Math.floor(window.devicePixelRatio || 1));
  const rect = host.getBoundingClientRect();
  for (const c of [canvasA, canvasB]) {
    c.width = Math.max(1, Math.floor(rect.width * dpr));
    c.height = Math.max(1, Math.floor(rect.height * dpr));
    c.style.width = `${rect.width}px`;
    c.style.height = `${rect.height}px`;
    const ctx = c.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.imageSmoothingEnabled = false;
  }
}

export function requestRender() {
  dirty = true;
  if (rafScheduled) return;
  rafScheduled = true;
  requestAnimationFrame(() => {
    rafScheduled = false;
    if (!dirty) return;
    dirty = false;
    draw();
  });
}

function draw() {
  if (!canvasA) return;
  renderMode({
    canvasA,
    canvasB,
    host,
    viewport: state.viewport,
    sliderPct: state.sliderPct,
    bitmaps: state.bitmaps,
    cell: currentCell(),
    scene: currentScene(),
    loupe: state.loupe,
  });
}

export function imageDims() {
  return referenceDims();
}
