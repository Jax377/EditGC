// Diagnostic layer switcher. The viewer's compare/slider canvas normally shows
// RGB input | RGB output. A "layer" swaps that bitmap source for a precomputed
// metric map (depth, edges, lines, ...) rendered by `gconbench-diagnostics`,
// so the same locked zoom/pan now inspects depth(in) vs depth(out). The scalar
// score for the active layer's metric is shown beside the toggles, so the
// number and the picture sit together.
//
// Layers come from manifest.layers_available = {metric: {layer: {kind,label}}}.
// Bitmaps load lazily per (layerKey, pair) and 404 gracefully when a pair was
// not precomputed (e.g. a --limit run).

import { state, currentCell } from "/static/viewer.js";
import { requestRender } from "/static/viewport.js";

// state.diag = { layer: "rgb" | "<metric>/<layer>", bitmaps: Map(key -> slot) }
// slot = { input: ImageBitmap|null, output: ImageBitmap|null, status }

function metricInfo(name) {
  return (state.manifest.metric_info || {})[name] || null;
}

export function activeLayer() {
  return state.diag?.layer || "rgb";
}

// Whether the user manually selected a layer this session. While false, the
// scene-type default (applyDefaultLayerForScene) may set the layer; once true,
// the user's pick is sticky. Session-only, no localStorage (per the design).
let userPickedLayer = false;
export function markUserPickedLayer() { userPickedLayer = true; }

// The most informative diagnostic layer for a cell. Prefers an estimator-vs-GT
// layer (it shows GT vs prediction -- the useful view on a gt_validation scene
// where input == output, which RGB / consistency layers render as two identical
// images). Falls back to any structural depth / normal / error layer, else "rgb".
export function preferredLayerForCell(cell) {
  if (!cell || !Array.isArray(cell.available_layers) || cell.available_layers.length === 0) {
    return "rgb";
  }
  const layers = cell.available_layers;
  // An explicit error map (depth_err / normals_err) is the most informative single
  // view: it shows where and how much the estimator deviates from GT, rather than
  // leaving the eye to difference two look-alike maps.
  const err = layers.find((k) => /_err$/.test(k));
  if (err) return err;
  const vsGt = layers.find((k) => k.includes("_vs_gt"));
  if (vsGt) return vsGt;
  return layers.find((k) => /error|normal|depth/i.test(k)) || "rgb";
}

// Set the default diagnostic layer for a scene, unless the user picked one this
// session. gt_validation scenes open on their best vs-GT / structural layer;
// every other scene type defaults back to RGB (so an edit scene never inherits a
// stale layer that it has no data for).
export function applyDefaultLayerForScene(scene, cell) {
  if (userPickedLayer) return;
  const want = scene?.scene_type === "gt_validation" ? preferredLayerForCell(cell) : "rgb";
  if (activeLayer() !== want) setLayer(want);
}

function layerMeta(key) {
  // key === "metric/layer" -> { metric, layer, kind, label }
  if (!key || key === "rgb") return null;
  const slash = key.indexOf("/");
  const metric = key.slice(0, slash);
  const layer = key.slice(slash + 1);
  const entry = ((state.manifest.layers_available || {})[metric] || {})[layer] || {};
  return {
    metric,
    layer,
    kind: entry.kind || "heatmap",
    label: entry.label || layer,
    input_label: entry.input_label || null,
    output_label: entry.output_label || null,
  };
}

// Per-half labels for the compare view (e.g. {input:"GT", output:"pred"}), or null
// when the layer declares none (RGB and legacy layers fall back to generic labels).
export function layerHalfLabels(key) {
  const m = layerMeta(key);
  if (!m || (!m.input_label && !m.output_label)) return null;
  return { input: m.input_label, output: m.output_label };
}

export function activeLayerKind() {
  return layerMeta(activeLayer())?.kind || null;
}

// Human label for a layer key (for empty-state messages / tags).
export function layerLabel(key) {
  return layerMeta(key)?.label || key;
}

// Whether this cell actually has the layer's artifacts on disk, from the
// manifest's per-cell ``available_layers``. RGB is always available. An older
// manifest without the field is treated as "unknown -> attempt" so the viewer
// still works against a stale server.
export function cellHasLayer(cell, key) {
  if (!cell || key === "rgb") return true;
  if (cell.available_layers === undefined) return true;
  return cell.available_layers.includes(key);
}

// ----- bitmap access (consumed by modes.js) ---------------------------------

export function diagBitmaps(cell) {
  if (!cell || activeLayer() === "rgb") return null;
  const key = `${activeLayer()}::${cell.pair_id}`;
  return state.diag.bitmaps.get(key) || null;
}

// Overlay vector payloads ({input, output}) for the active overlay layer.
export function overlayFor(cell) {
  if (!cell || activeLayerKind() !== "overlay") return null;
  const key = `${activeLayer()}::${cell.pair_id}`;
  return state.diag.overlays.get(key) || null;
}

function diagUrl(layerKey, pairId, which) {
  return `/api/diagnostics/${layerKey}/${pairId}__${which}.png`;
}

function overlayUrl(layerKey, pairId) {
  return `/api/diagnostics/${layerKey}/${pairId}.json`;
}

async function loadOne(url) {
  const resp = await fetch(url);
  if (!resp.ok) return null;
  const blob = await resp.blob();
  return await createImageBitmap(blob);
}

async function ensureLayerBitmaps() {
  const layer = activeLayer();
  if (layer === "rgb") return;
  const meta = layerMeta(layer);
  if (!meta) return;
  const cell = currentCell();
  if (!cell || cell.status !== "ok" || !cell.pair_id) return;

  // Availability is known up front from the manifest, so never fire a request
  // for a layer this cell lacks -- that 404 was how absence used to be
  // discovered (and what spammed the console). Record "missing" and let the
  // draw code show an honest empty state.
  if (!cellHasLayer(cell, layer)) {
    const k = `${layer}::${cell.pair_id}`;
    const map = meta.kind === "overlay" ? state.diag.overlays : state.diag.bitmaps;
    if (!map.has(k)) map.set(k, { input: null, output: null, status: "missing" });
    requestRender();
    return;
  }

  if (meta.kind === "overlay") { ensureOverlay(layer, cell); return; }

  const key = `${layer}::${cell.pair_id}`;
  if (state.diag.bitmaps.has(key)) return;
  const slot = { input: null, output: null, status: "loading" };
  state.diag.bitmaps.set(key, slot);
  try {
    const [inp, outp] = await Promise.all([
      loadOne(diagUrl(layer, cell.pair_id, "input")),
      loadOne(diagUrl(layer, cell.pair_id, "output")),
    ]);
    // The fetched bitmaps are valid for this (layer, pair) key no matter what
    // the user is looking at now, so always fill the slot. Leaving a stale
    // slot at status "loading" would block every retry via the has(key) guard
    // above, blanking the layer for this pair until a full reload.
    slot.input = inp;
    slot.output = outp;
    slot.status = inp || outp ? "loaded" : "missing";
    // Repaint only if the user is still on this layer + cell.
    if (activeLayer() !== layer || currentCell()?.pair_id !== cell.pair_id) return;
    requestRender();
    renderLayerBar();
  } catch (e) {
    slot.status = "error";
    console.warn("diagnostic load failed", key, e);
  }
}

async function ensureOverlay(layer, cell) {
  const key = `${layer}::${cell.pair_id}`;
  if (state.diag.overlays.has(key)) return;
  const slot = { input: null, output: null, status: "loading" };
  state.diag.overlays.set(key, slot);
  try {
    const resp = await fetch(overlayUrl(layer, cell.pair_id));
    if (resp.ok) {
      const payload = await resp.json();
      // Always fill the slot (same reasoning as ensureLayerBitmaps); only the
      // repaint is gated on the user still looking at this layer + cell.
      slot.input = payload.input || null;
      slot.output = payload.output || null;
      slot.status = "loaded";
      if (activeLayer() !== layer || currentCell()?.pair_id !== cell.pair_id) return;
      requestRender();
    } else {
      slot.status = "missing";
    }
  } catch (e) {
    slot.status = "error";
    console.warn("overlay load failed", key, e);
  }
}

// One factory for the full state.diag shape: the previous inline fallbacks
// omitted the overlays Map and would have thrown in ensureOverlay if reached.
function makeDiagState() {
  return { layer: "rgb", bitmaps: new Map(), overlays: new Map() };
}

// ----- UI -------------------------------------------------------------------

export function initLayers() {
  if (!state.diag) state.diag = makeDiagState();
  const bar = document.getElementById("layer-bar");
  const tabs = document.getElementById("layer-tabs");
  const avail = state.manifest.layers_available || {};

  // Flatten {metric:{layer:{...}}} into ordered toggle descriptors.
  const entries = [{ key: "rgb", label: "RGB", title: "Original images" }];
  for (const metric of Object.keys(avail).sort()) {
    const info = metricInfo(metric);
    for (const layer of Object.keys(avail[metric]).sort()) {
      const e = avail[metric][layer];
      entries.push({
        key: `${metric}/${layer}`,
        label: e.label || layer,
        title: info ? `${info.label}, ${info.blurb}` : metric,
      });
    }
  }

  if (entries.length <= 1) {
    bar.hidden = true; // no diagnostics precomputed
    return;
  }
  bar.hidden = false;
  tabs.innerHTML = "";
  for (const e of entries) {
    const btn = document.createElement("button");
    btn.dataset.key = e.key;
    btn.textContent = e.label;
    btn.title = e.title;
    btn.addEventListener("click", () => { markUserPickedLayer(); setLayer(e.key); });
    tabs.appendChild(btn);
  }
  renderLayerBar();
}

export function setLayer(key) {
  if (!state.diag) state.diag = makeDiagState();
  state.diag.layer = key;
  ensureLayerBitmaps();
  renderLayerBar();
  requestRender();
}

// Called on scene/preset change: load bitmaps for the new cell + refresh the bar.
export function refreshLayers() {
  ensureLayerBitmaps();
  renderLayerBar();
}

export function renderLayerBar() {
  const tabs = document.getElementById("layer-tabs");
  if (!tabs) return;
  const active = activeLayer();
  const cell = currentCell();
  for (const btn of tabs.children) {
    btn.classList.toggle("active", btn.dataset.key === active);
    // Dim layers this cell has no data for. Still clickable (you can select a
    // layer then arrow to a cell that has it); the dimming just tells the truth.
    btn.classList.toggle("no-data", !cellHasLayer(cell, btn.dataset.key));
  }
  renderLayerScore();
}

function renderLayerScore() {
  const el = document.getElementById("layer-score");
  if (!el) return;
  const meta = layerMeta(activeLayer());
  if (!meta) { el.textContent = ""; return; }
  const info = metricInfo(meta.metric);
  const cell = currentCell();
  const rec = cell?.metrics?.[meta.metric];
  const dir = info ? (info.lower_better ? "lower=consistent" : "higher=consistent") : "";
  if (!info) { el.textContent = ""; return; }
  if (!rec || rec.skipped || rec.value === null || rec.value === undefined) {
    el.textContent = `${info.label}: - (${dir})`;
    return;
  }
  const v = rec.value;
  const s = Math.abs(v) >= 100 ? v.toFixed(1) : Math.abs(v) >= 1 ? v.toFixed(3) : v.toFixed(4);
  el.textContent = `${info.label}: ${s}${info.unit ? " " + info.unit : ""}  (${dir})`;
}
