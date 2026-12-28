// Deep links: address a pair by URL.
//
//   #pair=<pair_id>&mode=slider&layer=<metric>/<layer>
//
// Audit queues link directly to the relevant pair and diagnostic layer.
// Navigation updates the URL so the current view can be shared.

import { state, selectScene, selectPreset } from "/static/viewer.js";
import { setMode, markUserPickedMode } from "/static/modes.js";
import { setLayer, markUserPickedLayer } from "/static/layers.js";

// Set while the router is driving navigation, so the navigation it causes does
// not immediately rewrite the hash it is still reading.
let applying = false;

export function initRouter() {
  window.addEventListener("hashchange", () => applyHash());
  applyHash();
}

function parseHash() {
  const raw = window.location.hash.replace(/^#/, "");
  if (!raw) return null;
  const out = {};
  for (const part of raw.split("&")) {
    const [k, v] = part.split("=");
    if (k && v !== undefined) out[decodeURIComponent(k)] = decodeURIComponent(v);
  }
  return Object.keys(out).length ? out : null;
}

/** Locate a pair in the manifest: which scene holds it. */
export function findPair(pairId) {
  const scenes = state.manifest?.scenes || [];
  for (let si = 0; si < scenes.length; si++) {
    if (scenes[si].cells.some((c) => c.pair_id === pairId)) return si;
  }
  return -1;
}

/**
 * Navigate to a pair, then optionally set the mode and diagnostic layer.
 *
 * selectScene() rebuilds filteredCells and applies the scene's DEFAULT mode and
 * layer, so the cell lookup and any explicit mode/layer must happen after it has
 * settled, hence the microtask. Doing it before would have the scene default
 * silently overwrite the layer the caller asked for.
 */
export function goToPair(pairId, { mode, layer } = {}) {
  const si = findPair(pairId);
  if (si < 0) return false;
  applying = true;
  selectScene(si);
  queueMicrotask(() => {
    const pi = state.filteredCells.findIndex((c) => c.pair_id === pairId);
    if (pi >= 0) selectPreset(pi);
    if (mode) {
      markUserPickedMode();
      setMode(mode);
    }
    if (layer) {
      markUserPickedLayer();
      setLayer(layer);
    }
    applying = false;
    updateHash();
  });
  return true;
}

function applyHash() {
  const q = parseHash();
  if (!q || !q.pair || !state.manifest) return;
  const cur = state.filteredCells?.[state.presetIdx];
  if (cur && cur.pair_id === q.pair && !q.layer && !q.mode) return; // already there
  goToPair(q.pair, { mode: q.mode, layer: q.layer });
}

/** Reflect the current cell in the address bar (replace, never push: arrowing
 *  through 24 presets must not bury the Back button under 24 entries). */
export function updateHash() {
  if (applying || !state.manifest) return;
  const cell = state.filteredCells?.[state.presetIdx];
  if (!cell?.pair_id) return;
  const parts = [`pair=${cell.pair_id}`];
  const layer = state.diag?.layer;
  if (layer && layer !== "rgb") parts.push(`layer=${encodeURIComponent(layer)}`);
  const next = `#${parts.join("&")}`;
  if (window.location.hash !== next) {
    history.replaceState(null, "", next);
  }
}
