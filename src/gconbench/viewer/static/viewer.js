// GConBench viewer entry point.
//
// Single state object, mutated through navigation actions. Components read it
// in their renderXxx() functions and the viewport listens for `viewer:render`
// events. Image bitmaps are loaded two-tier: previews on scene load,
// full-res promoted on idle (>250 ms) or zoom past 1x.

import { initViewport, requestRender, recomputeFitViewport } from "/static/viewport.js";
import { setMode, currentMode, refreshModeAvailability, applyDefaultModeForScene, markUserPickedMode } from "/static/modes.js";
import { renderSidebar, renderMetadata, applyPresetFilters, cellSignature } from "/static/sidebar.js";
import { initBookmarks, addBookmark } from "/static/bookmarks.js";
import { initRegen, toggleRegenFlag } from "/static/regen.js";
import { initLayers, refreshLayers, applyDefaultLayerForScene } from "/static/layers.js";
import { initDock, setDockView, toggleDock } from "/static/dock.js";
import { initRouter, updateHash } from "/static/router.js";
import { initAudit, step as auditStep } from "/static/audit.js";

export const state = {
  manifest: null,
  sceneIdx: 0,
  presetIdx: 0,
  filteredCells: [],          // cells for current scene after filtering
  filters: {},                // group -> show?; absent = shown (default permissive)
  viewport: { x: 0, y: 0, zoom: 1.0 },
  hasInteracted: false,        // tracks whether user has zoomed/panned
  sliderPct: 0.5,
  bitmaps: {
    input: null,               // { preview, full, sha, path, dims }
    cells: new Map(),          // preset_name -> { preview, full, sha, path, dims, pairId }
    inputCrops: new Map(),     // cellKey -> input bitmap cut to that cell's input_crop
  },
  diff: {
    stats: new Map(),          // pair_id -> stats
  },
  diag: {
    layer: "rgb",              // "rgb" | "<metric>/<layer>"
    bitmaps: new Map(),        // "<layerKey>::<pair_id>" -> { input, output, status } (heatmap/rgb)
    overlays: new Map(),       // "<layerKey>::<pair_id>" -> { input, output, status } (vector payloads)
  },
  loupe: { active: false, x: 0, y: 0 },
  fullscreen: false,
  regenFlags: new Set(),        // pair_ids flagged for regeneration (server-synced)
  regenRecords: {},             // pair_id -> {provider_id, preset_name, prompt_text, ...}
};

let idleTimer = null;

// ----- bootstrap ------------------------------------------------------------

(async function init() {
  const resp = await fetch("/api/manifest");
  if (!resp.ok) {
    document.body.innerHTML = `<pre style="color:#d96363;padding:20px;">failed to load /api/manifest: ${resp.status}</pre>`;
    return;
  }
  state.manifest = await resp.json();

  document.getElementById("meta-run").textContent = state.manifest.run_id;
  document.getElementById("meta-provider").textContent =
    state.manifest.provider_ids.join(", ") || "-";

  initViewport();
  initBookmarks();
  initRegen();
  initLayers();
  initDock();
  wireModeTabs();
  wireFilters();
  wireKeyboard();
  wireHelp();
  wireFullscreen();

  if (state.manifest.scenes.length === 0) {
    document.getElementById("viewport-tag").textContent = "no scenes in this run";
    return;
  }

  selectScene(0);
  // After the first scene is up: the audit queue (which may be absent), then the
  // router, which overrides that default scene if the URL names a pair.
  await initAudit();
  initRouter();
})();

// ----- navigation -----------------------------------------------------------

export function selectScene(idx) {
  const prevCell = currentCell();   // carry the selection across scenes (compare same prompt)
  const n = state.manifest.scenes.length;
  state.sceneIdx = ((idx % n) + n) % n;
  // Keep zoom/pan across scene switches (like preset swaps) so the same region
  // can be compared scene to scene. Only the first load (or an explicit R reset)
  // fits to view; once the user has zoomed/panned, the viewport is left alone.
  state.sliderPct = 0.5;
  state.bitmaps.input = null;
  state.bitmaps.cells.clear();
  state.bitmaps.inputCrops.clear();

  applyPresetFilters();
  state.presetIdx = matchPresetIndex(prevCell);

  // Scene-type-aware default lens (session-sticky: a no-op once the user has
  // manually picked a mode/layer). gt_validation -> compare + best vs-GT layer;
  // variant -> capture strip; edit / mixed -> compare + RGB.
  applyDefaultModeForScene(currentScene());
  applyDefaultLayerForScene(currentScene(), currentCell());

  document.getElementById("meta-scene-counter").textContent =
    `${state.sceneIdx + 1} / ${state.manifest.scenes.length}`;

  loadCurrentSceneBitmaps();
  renderSidebar();
  renderMetadata();
  refreshLayers();
  refreshModeAvailability();
  if (!state.hasInteracted) recomputeFitViewport();   // fit only until the user takes control
  requestRender();
}

// Keep the same image/prompt selected when switching scenes so they can be
// compared side by side. Match the previous cell by scene-independent signature;
// fall back to the same ordinal slot, then the first cell.
function matchPresetIndex(prevCell) {
  const cells = state.filteredCells;
  if (cells.length === 0) return -1;
  if (prevCell) {
    const meta = state.manifest.preset_meta || {};
    const sig = cellSignature(prevCell, meta);
    const i = cells.findIndex((c) => cellSignature(c, meta) === sig);
    if (i >= 0) return i;
    if (state.presetIdx >= 0 && state.presetIdx < cells.length) return state.presetIdx;
  }
  return 0;
}

export function selectPreset(idx) {
  if (state.filteredCells.length === 0) return;
  const n = state.filteredCells.length;
  state.presetIdx = ((idx % n) + n) % n;
  scheduleFullResPromotion();
  updateHash();   // keep the address bar a shareable link to the current pair
  renderSidebar();
  // Follow the selection: if arrowing/clicking moved it out of view, scroll the
  // sidebar the minimum amount to reveal it ("nearest" is a no-op when already
  // visible, so it never yanks the list to the top).
  const activeEl = document.querySelector("#preset-list .preset-item.active");
  if (activeEl) activeEl.scrollIntoView({ block: "nearest", inline: "nearest" });
  renderMetadata();
  refreshLayers();
  refreshModeAvailability();
  requestRender();
}

export function currentScene() {
  return state.manifest.scenes[state.sceneIdx];
}

export function currentCell() {
  return state.filteredCells[state.presetIdx];
}

// Stable per-cell key. preset_name alone is NOT unique: a scene holds one cell
// per (preset, provider, sample), so keying caches by preset would show the
// last-loaded provider's image next to another cell's metrics and metadata.
export function cellKey(cell) {
  return cell.pair_id || `${cell.preset_name}|${cell.provider_id}|${cell.sample_idx}`;
}

// ----- bitmap loading -------------------------------------------------------

function loadCurrentSceneBitmaps() {
  const scene = currentScene();
  if (!scene) return;

  // Input first (small).
  state.bitmaps.input = {
    preview: null,
    full: null,
    sha: scene.input.sha256,
    path: scene.input.path,
    dims: { w: scene.input.width, h: scene.input.height },
    status: "loading",
  };
  loadBitmap(
    `/preview/${scene.input.sha256}.jpg`,
    `/data/${scene.input.path}`,
  ).then((bm) => {
    if (currentScene() !== scene) return;       // stale
    state.bitmaps.input.preview = bm;
    state.bitmaps.input.full = bm;              // input is small; promote immediately
    state.bitmaps.input.status = "loaded";
    // An aligned cell compares its output against part of the input (the box the
    // editor's model received, schema ImageRef.crop); give it that part as its own
    // bitmap so every mode draws the INPUT exactly as the metrics read it. The output
    // of an exactly aligned cell (cell.output_box, schema ImageRef.resample_box) is
    // drawn as stored; only the server-side diff resamples it (docs/editor_alignment.md).
    for (const cell of scene.cells) {
      if (!cell.input_crop) continue;
      cropBitmap(bm, cell.input_crop, scene.input.width, scene.input.height).then((cbm) => {
        if (currentScene() !== scene) return;
        state.bitmaps.inputCrops.set(cellKey(cell), cbm);
        requestRender();
      });
    }
    if (!state.hasInteracted && state.viewport.zoom === 1.0) recomputeFitViewport();
    requestRender();
  }).catch((e) => {
    // Without this the rejection is unhandled and the input half shows the
    // placeholder shimmer forever with status stuck at "loading".
    console.warn("input load failed", scene.input.path, e);
    if (currentScene() !== scene) return;
    state.bitmaps.input.status = "error";
    requestRender();
  });

  // All ok cells: previews.
  for (const cell of scene.cells) {
    if (cell.status !== "ok") continue;
    const slot = {
      preview: null,
      full: null,
      sha: cell.output.sha256,
      path: cell.output.path,
      dims: { w: cell.output.width, h: cell.output.height },
      pairId: cell.pair_id,
      provider: cell.provider_id,
      status: "loading",
    };
    state.bitmaps.cells.set(cellKey(cell), slot);
    loadBitmap(
      `/preview/${cell.output.sha256}.jpg`,
      `/data/${cell.output.path}`,
    ).then((bm) => {
      if (currentScene() !== scene) return;     // stale
      slot.preview = bm;
      slot.status = "preview";
      renderSidebar();
      const cur = currentCell();
      if (cur && cellKey(cur) === cellKey(cell)) requestRender();
    }).catch((e) => {
      console.warn("preview load failed", cell.preset_name, e);
      slot.status = "error";
      renderSidebar();
    });
  }
}

// ``crop`` is in the full-resolution input's pixels; ``bm`` may be a smaller preview.
async function cropBitmap(bm, crop, fullW, fullH) {
  const [x0, y0, x1, y1] = crop;
  const kx = bm.width / fullW, ky = bm.height / fullH;
  const w = Math.max(1, Math.round((x1 - x0) * kx)), h = Math.max(1, Math.round((y1 - y0) * ky));
  const c = new OffscreenCanvas(w, h);
  c.getContext("2d").drawImage(bm, x0 * kx, y0 * ky, (x1 - x0) * kx, (y1 - y0) * ky, 0, 0, w, h);
  return await createImageBitmap(c);
}

async function loadBitmap(previewUrl, fullUrl) {
  // Try preview first; fall back to full if no preview cached.
  let resp = await fetch(previewUrl);
  if (!resp.ok && resp.status === 404) {
    resp = await fetch(fullUrl);
  }
  if (!resp.ok) throw new Error(`fetch ${previewUrl} -> ${resp.status}`);
  const blob = await resp.blob();
  return await createImageBitmap(blob);
}

function scheduleFullResPromotion() {
  if (idleTimer) clearTimeout(idleTimer);
  idleTimer = setTimeout(promoteCurrentToFull, 250);
}

export function onZoomInteraction() {
  state.hasInteracted = true;
  document.getElementById("viewport-host").classList.add("has-interacted");
  if (state.viewport.zoom > 1.0) promoteCurrentToFull();
}

async function promoteCurrentToFull() {
  const cell = currentCell();
  if (!cell) return;
  const slot = state.bitmaps.cells.get(cellKey(cell));
  if (!slot || slot.full || slot._loadingFull) return;
  slot._loadingFull = true;
  try {
    const resp = await fetch(`/data/${slot.path}`);
    if (!resp.ok) throw new Error(`status ${resp.status}`);
    const blob = await resp.blob();
    const bm = await createImageBitmap(blob);
    if (currentScene().cells.indexOf(cell) === -1) return;  // scene changed
    slot.full = bm;
    slot.status = "full";
    renderSidebar();
    requestRender();
  } catch (e) {
    console.warn("full-res load failed", slot.path, e);
  } finally {
    slot._loadingFull = false;
  }
}

// ----- mode + filter wiring -------------------------------------------------

function wireModeTabs() {
  for (const btn of document.querySelectorAll("#mode-tabs button")) {
    btn.addEventListener("click", () => {
      markUserPickedMode();
      setMode(btn.dataset.mode);
    });
  }
}

function wireFilters() {
  // Checkboxes are rebuilt per scene (renderPresetFilters), so delegate from the
  // stable container instead of binding each box once at init.
  const host = document.getElementById("preset-filters");
  if (!host) return;
  host.addEventListener("change", (e) => {
    const cb = e.target;
    if (!cb || cb.tagName !== "INPUT" || cb.type !== "checkbox") return;
    state.filters[cb.dataset.cat] = cb.checked;
    const prev = currentCell();
    applyPresetFilters();
    if (state.filteredCells.length === 0) {
      state.presetIdx = -1;
    } else {
      const idx = prev ? state.filteredCells.indexOf(prev) : -1;
      state.presetIdx = idx >= 0 ? idx : 0;
    }
    // The filter may have moved us onto a different cell: load its
    // diagnostic layers and schedule full-res like selectPreset does.
    refreshLayers();
    refreshModeAvailability();
    scheduleFullResPromotion();
    renderSidebar();
    renderMetadata();
    requestRender();
  });
}

function wireKeyboard() {
  window.addEventListener("keydown", (e) => {
    // Don't intercept when typing in an input or operating a dropdown.
    if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA" || e.target.tagName === "SELECT") return;
    // Don't shadow browser shortcuts (Ctrl+1 switches tabs, not modes).
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    // Don't steal Space/Enter from a focused button: preventDefault on Space
    // keydown suppresses the button's keyboard activation. Arrows and letters
    // stay global so navigation keeps working after clicking a toggle.
    if (e.target.tagName === "BUTTON" && (e.key === " " || e.key === "Enter")) return;
    const help = document.getElementById("help-overlay");
    if (!help.hidden && e.key === "Escape") {
      help.hidden = true;
      e.preventDefault();
      return;
    }
    switch (e.key) {
      case "ArrowLeft": selectScene(state.sceneIdx - 1); e.preventDefault(); break;
      case "ArrowRight": selectScene(state.sceneIdx + 1); e.preventDefault(); break;
      case "ArrowUp": selectPreset(state.presetIdx - 1); e.preventDefault(); break;
      case "ArrowDown": selectPreset(state.presetIdx + 1); e.preventDefault(); break;
      case "1": markUserPickedMode(); setMode("compare"); break;
      case "2": markUserPickedMode(); setMode("slider"); break;
      case "3": markUserPickedMode(); setMode("grid"); break;
      case "4": markUserPickedMode(); setMode("diff"); break;
      case "5": markUserPickedMode(); setMode("capturestrip"); break;
      case " ":
        if (currentMode() === "slider") {
          state.sliderPct = state.sliderPct < 0.25 ? 0.5 : state.sliderPct < 0.75 ? 1.0 : 0.0;
          requestRender();
        }
        e.preventDefault();
        break;
      case "g": case "G": setDockView("scatter"); break;
      case "x": case "X": setDockView("expect"); break;
      case "h": case "H": setDockView("matrix"); break;
      case "i": case "I": setDockView("inspect"); break;
      case "m": case "M": toggleDock(); break;
      case "r": case "R": recomputeFitViewport(); state.hasInteracted = false; requestRender(); break;
      case "f": case "F": toggleFullscreen(); break;
      case "b": case "B": addBookmark(); break;
      case "d": case "D": toggleRegenFlag(); break;
      case "[": auditStep(-1); e.preventDefault(); break;
      case "]": auditStep(+1); e.preventDefault(); break;
      case "z": case "Z": if (!e.repeat) { state.loupe.active = true; requestRender(); } break;
      case "?": case "/": toggleHelp(); break;
      case "Escape":
        if (state.fullscreen) toggleFullscreen();
        break;
    }
  });
  window.addEventListener("keyup", (e) => {
    if (e.key === "z" || e.key === "Z") {
      state.loupe.active = false;
      requestRender();
    }
  });
}

function wireHelp() {
  document.getElementById("btn-help").addEventListener("click", toggleHelp);
  document.getElementById("btn-help-close").addEventListener("click", toggleHelp);
  document.getElementById("help-overlay").addEventListener("click", (e) => {
    if (e.target.id === "help-overlay") toggleHelp();
  });
}

function wireFullscreen() {
  document.getElementById("btn-fullscreen").addEventListener("click", toggleFullscreen);
}

function toggleHelp() {
  const help = document.getElementById("help-overlay");
  help.hidden = !help.hidden;
}

function toggleFullscreen() {
  state.fullscreen = !state.fullscreen;
  document.body.classList.toggle("fullscreen", state.fullscreen);
  // Canvas needs to recompute its backing store size.
  requestAnimationFrame(() => {
    recomputeFitViewport();
    requestRender();
  });
}
