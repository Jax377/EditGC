// Sidebar (scenes, presets, filters) + bottom metadata strip.

import { state, currentScene, currentCell, selectScene, selectPreset, cellKey } from "/static/viewer.js";
import { renderDock } from "/static/dock.js";

// Display groups in the order a scene reads top-to-bottom: the real source
// captures first (multilum illuminations / time-lapse variants of the same
// geometry), then the generated prompt edits, then anything else. "calibration"
// only appears when a run actually has calibration cells (data-driven filters).
const GROUP_ORDER = ["real_variants", "preserving", "changing", "calibration", "other"];
const GROUP_LABELS = {
  real_variants: "Real variants",
  preserving: "Preserving",
  changing: "Changing",
  calibration: "Calibration",
  other: "Other",
};

// A cell's display group. Real appearance variants (positive controls like the
// multilum relightings) are first-class, independent of the preset category
// (which they leave empty), so they group and filter on their own.
export function groupOf(cell, meta) {
  if (cell.pair_kind === "real_real" || cell.role === "positive_control") return "real_variants";
  const cat = (meta[cell.preset_name] || {}).category || "";
  return cat || "other";
}

// Human label for a cell in the preset list. Real variants share one preset_name
// ("positive_control"), so surface their illumination index (dir_N from the
// output path) instead of repeating the role 8-24 times.
function cellDisplayName(cell, group) {
  if (group === "real_variants" && cell.output?.path) {
    const base = cell.output.path.split("/").pop() || "";
    const m = base.match(/dir_(\d+)/);
    if (m) return `dir_${m[1]}`;
    return base.replace(/\.[^.]+$/, "");
  }
  return cell.preset_name;
}

// Scene-independent identity of a cell, so the same prompt / illumination can be
// re-selected after switching scenes (every scene shares the same preset grid).
// Real variants share one preset_name, so their dir index (via cellDisplayName)
// is what distinguishes them.
export function cellSignature(cell, meta) {
  const g = groupOf(cell, meta);
  return `${g}|${cellDisplayName(cell, g)}|${cell.provider_id || ""}|${cell.sample_idx ?? 0}`;
}

function groupRank(g) {
  const i = GROUP_ORDER.indexOf(g);
  return i < 0 ? GROUP_ORDER.length : i;
}

export function applyPresetFilters() {
  const scene = currentScene();
  const meta = state.manifest.preset_meta || {};
  const cells = (scene?.cells || []).filter(
    (cell) => state.filters[groupOf(cell, meta)] !== false, // absent = shown
  );
  // Order by group so the list, keyboard nav, and presetIdx all agree (Array
  // sort is stable, so original within-group order is preserved).
  cells.sort((a, b) => groupRank(groupOf(a, meta)) - groupRank(groupOf(b, meta)));
  state.filteredCells = cells;
}

export function renderSidebar() {
  // The whole sidebar is one scroll container; rebuilding the preset list
  // (innerHTML reset) would collapse its height and clamp scrollTop to the top.
  // Save and restore the scroll position so switching scenes / presets keeps the
  // list where the user left it.
  const sb = document.getElementById("sidebar");
  const savedTop = sb ? sb.scrollTop : 0;
  renderSceneList();
  renderPresetFilters();
  renderPresetList();
  renderPreloadStatus();
  renderDock();
  if (sb) sb.scrollTop = savedTop;
}

// Build a filter checkbox per group PRESENT in the current scene, in canonical
// order. Groups with no cells (e.g. calibration in a run without it) get no
// toggle. Rebuilt only when the set of present groups changes; otherwise just
// re-sync the checked state (cheap, no flicker on preset navigation).
function renderPresetFilters() {
  const host = document.getElementById("preset-filters");
  if (!host) return;
  const scene = currentScene();
  const meta = state.manifest.preset_meta || {};
  const seen = new Set();
  for (const c of scene?.cells || []) seen.add(groupOf(c, meta));
  const ordered = GROUP_ORDER.filter((g) => seen.has(g));
  for (const g of seen) if (!ordered.includes(g)) ordered.push(g);

  const sig = ordered.join(",");
  if (host._sig === sig) {
    for (const cb of host.querySelectorAll("input[type=checkbox]")) {
      cb.checked = state.filters[cb.dataset.cat] !== false;
    }
    return;
  }
  host._sig = sig;
  host.innerHTML = "";
  for (const g of ordered) {
    const label = document.createElement("label");
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.dataset.cat = g;
    cb.checked = state.filters[g] !== false;
    const span = document.createElement("span");
    span.textContent = GROUP_LABELS[g] || g;
    label.appendChild(cb);
    label.appendChild(document.createTextNode(" "));
    label.appendChild(span);
    host.appendChild(label);
  }
}

function renderSceneList() {
  const list = document.getElementById("scene-list");
  if (!list._built || list._sceneCount !== state.manifest.scenes.length) {
    list.innerHTML = "";
    state.manifest.scenes.forEach((scene, idx) => {
      const li = document.createElement("li");
      li.className = "scene-item";
      li.dataset.idx = idx;
      const failed = scene.counts?.failed || 0;
      const total = scene.counts?.total || 0;
      li.innerHTML = `
        <span class="scene-num">${idx + 1}</span>
        <span class="scene-name" title="${escapeAttr(scene.item_id)}">${escapeText(scene.scene_label)}</span>
        ${scene.has_gt ? `<span class="scene-badge gt" title="ground-truth geometry">GT</span>` : ""}
        ${scene.n_real_variants > 0 ? `<span class="scene-badge var" title="${scene.n_real_variants} real appearance variants">×${scene.n_real_variants}</span>` : ""}
        ${failed > 0 ? `<span class="scene-badge warn">⚠ ${failed}/${total}</span>` : ""}
      `;
      li.addEventListener("click", () => selectScene(idx));
      list.appendChild(li);
    });
    list._built = true;
    list._sceneCount = state.manifest.scenes.length;
  }
  for (const el of list.children) {
    el.classList.toggle("active", parseInt(el.dataset.idx, 10) === state.sceneIdx);
  }
  // Note: no scrollIntoView on the active scene. The scene and preset lists share
  // one scroll container, so pulling the active scene into view would yank the
  // sidebar to the top and lose the user's place in the preset list.
}

function renderPresetList() {
  const list = document.getElementById("preset-list");
  list.innerHTML = "";
  const scene = currentScene();
  if (!scene) return;
  const meta = state.manifest.preset_meta || {};

  // Group filtered cells by display group, in canonical order. filteredCells is
  // already group-sorted, so flatIdx here matches the selection index.
  const groups = new Map();
  for (const g of GROUP_ORDER) groups.set(g, []);
  for (const cell of state.filteredCells) {
    const g = groupOf(cell, meta);
    if (!groups.has(g)) groups.set(g, []);
    groups.get(g).push(cell);
  }

  let flatIdx = 0;
  for (const [g, cells] of groups) {
    if (cells.length === 0) continue;
    const label = document.createElement("li");
    label.className = "preset-group-label";
    label.textContent = GROUP_LABELS[g] || g;
    list.appendChild(label);
    for (const cell of cells) {
      const li = document.createElement("li");
      const ok = cell.status === "ok";
      const flagged = cell.pair_id && state.regenFlags && state.regenFlags.has(cell.pair_id);
      li.className = "preset-item" + (ok ? "" : " failed") + (flagged ? " regen-flagged" : "");
      const idx = flatIdx++;
      li.dataset.idx = idx;
      li.classList.toggle("active", idx === state.presetIdx);

      const slot = state.bitmaps.cells.get(cellKey(cell));
      const loadClass = slot?.full ? "full" : (slot?.preview ? "preview" : "");
      const name = cellDisplayName(cell, g);

      li.innerHTML = `
        <span class="cat-dot ${g}"></span>
        <span class="preset-name" title="${escapeAttr(cell.preset_name)}">${escapeText(name)}</span>
        ${ok ? `<span class="preset-load-dot ${loadClass}" title="${loadClass || 'pending'}"></span>`
              : `<span class="scene-badge warn" title="${escapeAttr(cell.error || "failed")}">⚠</span>`}
      `;
      li.addEventListener("click", () => selectPreset(idx));
      list.appendChild(li);
    }
  }
}

function renderPreloadStatus() {
  const el = document.getElementById("preload-status");
  const scene = currentScene();
  if (!scene) { el.textContent = ""; return; }
  let loaded = 0, total = 0, fullCount = 0;
  for (const cell of scene.cells) {
    if (cell.status !== "ok") continue;
    total += 1;
    const slot = state.bitmaps.cells.get(cellKey(cell));
    if (slot?.preview || slot?.full) loaded += 1;
    if (slot?.full) fullCount += 1;
  }
  el.textContent = `preview ${loaded}/${total}  ·  full ${fullCount}/${total}`;
}

export function renderMetadata() {
  const cell = currentCell();
  const meta = state.manifest.preset_meta || {};
  const scene = currentScene();
  const dimsEl = document.getElementById("md-dims");
  const presetEl = document.getElementById("md-preset");
  const categoryEl = document.getElementById("md-category");
  const intensityEl = document.getElementById("md-intensity");
  const bandEl = document.getElementById("md-band");
  const sanityEl = document.getElementById("md-sanity");
  const promptEl = document.getElementById("md-prompt");
  const pairEl = document.getElementById("md-pair");
  const providerEl = document.getElementById("md-provider");
  const licenseEl = document.getElementById("md-license");
  const sceneTypeEl = document.getElementById("md-scenetype");
  const kindEl = document.getElementById("md-kind");
  const roleEl = document.getElementById("md-role");
  const gtEl = document.getElementById("md-gt");
  const polarityEl = document.getElementById("md-polarity");
  const regenEl = document.getElementById("md-regen");

  // Scene-type chip is scene-level (it drives the default lens), so show it even
  // when no cell is selected.
  if (scene && scene.scene_type) {
    sceneTypeEl.textContent = scene.scene_type;
    sceneTypeEl.dataset.type = scene.scene_type;
    sceneTypeEl.hidden = false;
  } else {
    sceneTypeEl.hidden = true;
  }

  if (!cell) {
    presetEl.textContent = "-";
    categoryEl.textContent = "-"; categoryEl.dataset.cat = "";
    intensityEl.textContent = "-";
    bandEl.textContent = "-"; bandEl.dataset.band = "";
    sanityEl.hidden = true;
    promptEl.textContent = "-";
    pairEl.textContent = "";
    providerEl.textContent = "-";
    licenseEl.textContent = "-";
    dimsEl.textContent = "-";
    kindEl.hidden = true; roleEl.hidden = true; gtEl.hidden = true; polarityEl.hidden = true;
    if (regenEl) regenEl.hidden = true;
    return;
  }

  if (regenEl) {
    regenEl.hidden = !(cell.pair_id && state.regenFlags && state.regenFlags.has(cell.pair_id));
  }

  // Per-cell type chips: pair_kind always, role / GT / polarity only when set.
  kindEl.textContent = cell.pair_kind || ""; kindEl.hidden = !cell.pair_kind;
  roleEl.textContent = cell.role || ""; roleEl.hidden = !cell.role;
  gtEl.hidden = !cell.has_gt;
  polarityEl.textContent = cell.control_polarity || ""; polarityEl.hidden = !cell.control_polarity;

  const m = meta[cell.preset_name] || {};
  presetEl.textContent = cell.preset_name;
  categoryEl.textContent = m.category || "-";
  categoryEl.dataset.cat = m.category || "";
  intensityEl.textContent = `intensity: ${m.intensity || "-"}`;
  bandEl.textContent = `expected: ${m.expected_band || "-"}`;
  bandEl.dataset.band = m.expected_band || "";
  promptEl.textContent = m.prompt_text || "-";
  pairEl.textContent = cell.pair_id ? `pair ${cell.pair_id}` : "";
  providerEl.textContent = cell.provider_version || cell.provider_id || "-";
  licenseEl.textContent = cell.license || "-";

  if (scene && cell.output) {
    const ix = scene.input;
    const ox = cell.output;
    const ratio = ix.width > 0 ? (ox.width / ix.width).toFixed(2) : "-";
    dimsEl.textContent = `input ${ix.width}×${ix.height}  ·  output ${ox.width}×${ox.height}  ·  ${ratio}× NN`;
  } else {
    dimsEl.textContent = "-";
  }

  renderSanityChip(cell, m, sanityEl);
}

function renderSanityChip(cell, meta, el) {
  // Sanity: when we have diff stats for this pair, compare the mean delta to
  // the preset's expected_band. Mismatch -> warn/err. This is a heuristic
  // first-pass surface, not a metric.
  const stats = state.diff.stats.get(cell.pair_id);
  if (!stats) { el.hidden = true; return; }
  el.hidden = false;
  const mean = stats.mean;
  const band = meta.expected_band || "";

  // Rough thresholds calibrated for 0..255 abs-channel deltas.
  // none: <2 expected; small: 2..10; moderate: 10..30; large: >30.
  let expectMin = 0, expectMax = 255;
  if (band === "none")     { expectMin = 0; expectMax = 4; }
  else if (band === "small")    { expectMin = 1; expectMax = 12; }
  else if (band === "moderate") { expectMin = 6; expectMax = 40; }
  else if (band === "large")    { expectMin = 20; expectMax = 255; }

  let cls = "ok", note = "in band";
  if (mean < expectMin) {
    cls = (band === "moderate" || band === "large") ? "warn" : "ok";
    note = "below band";
  } else if (mean > expectMax) {
    cls = "err";
    note = "above band";
  }
  el.className = `md-badge sanity ${cls}`;
  el.textContent = `sanity: ${note} (μ=${mean.toFixed(1)})`;
}

function escapeAttr(s) {
  return String(s).replace(/"/g, "&quot;").replace(/</g, "&lt;");
}
function escapeText(s) {
  return String(s).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
}
